"""Refresh the data island of Best_Cars.html from a verified Best Cars snapshot."""

import argparse
import csv
import gzip
import hashlib
import json
import logging
import math
import os
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).with_name("Best_Cars.html")
OPEN = '<script type="application/json" id="snapshot">'
CLOSE = "</script>"
LOG = logging.getLogger(__name__)
METRICS = {
    "adac": ("breakdowns_per_1000", "per_1000_vehicles"),
    "traficom": ("inspection_failure_pct", "percent"),
    "tuv": ("significant_defects_pct", "percent"),
}


def checked_table(*, directory: Path, manifest: dict, name: str) -> list[dict]:
    """Read one checksum-verified, size-checked snapshot table.

    Args:
        directory: Resolved directory of the snapshot.
        manifest: Corresponding versioned manifest.
        name: Evidence or events table identifier.

    Returns:
        Original strings, retaining the distinction between blanks and zero.

    Raises:
        ValueError: For unexpected files, corrupt data or mismatched row counts.
    """
    spec = manifest["files"][name]
    path = directory / f"{name}.tsv.gz"
    if spec["name"] != path.name or path.resolve().parent != directory:
        raise ValueError(f"Unexpected file path for {name}.")
    with path.open(mode="rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}.")
    with gzip.open(
        filename=path, mode="rt", encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(f=stream, delimiter="\t", strict=True))
    if (
        len(rows)
        != manifest[{"evidence": "evidence_rows", "events": "event_rows"}[name]]
    ):
        raise ValueError(f"Row count mismatch: {name}.")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Inconsistent columns: {name}.")
    return rows


def number(*, cell: str, minimum: int = 0) -> int:
    """Parse an integer-like cell without silently truncating it.

    Args:
        cell: Numeric TSV value, possibly written as a decimal.
        minimum: Smallest allowed value.

    Returns:
        Validated integer.

    Raises:
        ValueError: For a fractional, non-finite or out-of-range value.
    """
    value = float(cell)
    if not value.is_integer() or value < minimum or value > 2**53 - 1:
        raise ValueError(f"Invalid integer: {cell!r}")
    return int(value)


def checked_url(*, url: str) -> str:
    """Validate a public source link before embedding it.

    Args:
        url: Source address from the snapshot.

    Returns:
        Original address if HTTPS and well formed.

    Raises:
        ValueError: For unsupported or malformed links.
    """
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("Expected an HTTPS source URL.")
    return url


def pack(*, rows: list[dict]) -> dict:
    """Compact repeated labels while retaining raw values and exact cohort keys.

    Args:
        rows: Canonical evidence records for three supported sources.

    Returns:
        Linked model, label and cohort tables for the offline viewer.

    Raises:
        ValueError: For incompatible units, ambiguous keys or invalid counts.
    """
    models, labels, groups = {}, {}, {}
    model_indices = {}
    seen = set()
    for row in rows:
        source = row["source_id"]
        if METRICS.get(source) != (row["metric"], row["unit"]):
            raise ValueError(f"Unexpected metric or source: {source!r}.")
        report, year, low, high, start, end = (
            number(cell=row[field])
            for field in (
                "report_year",
                "observation_year",
                "age_min",
                "age_max",
                "cohort_year_start",
                "cohort_year_end",
            )
        )
        group = f"age_{low}_{high}" if source == "tuv" else f"registration_{start}"
        if (
            not 0 < low <= high <= 100
            or year - start != high
            or year - end != low
            or (source != "tuv" and low != high)
            or group != row["comparison_group"]
        ):
            raise ValueError("Unexpected registration or age cohort.")
        key = source, report, year, group
        model = row["model_id"]
        if not model.strip() or not row["make"].strip() or not row["model"].strip():
            raise ValueError("Missing model identity.")
        if (key, model) in seen:
            raise ValueError(f"Duplicate model in cohort: {model}.")
        seen.add((key, model))
        grouped = {"false": "series", "true": "group"}[row["model_grouped"].lower()]
        if source == "traficom" and "yhteensä" in row["model"].casefold():
            grouped = "total"
        item = models.setdefault(model, [model, row["make"], row["model"], grouped])
        if (item[1], item[3]) != (row["make"], grouped):
            raise ValueError("Inconsistent identity within a model series.")
        index = model_indices.setdefault(model, len(models) - 1)
        label = labels.setdefault(row["source_model"], len(labels))
        url = checked_url(url=row["source_url"])
        context = groups.setdefault(
            key,
            {
                "s": source,
                "report": report,
                "year": year,
                "lo": low,
                "hi": high,
                "first": start,
                "last": end,
                "group": group,
                "url": url,
                "points": [],
            },
        )
        if (context["url"], context["lo"], context["hi"]) != (url, low, high):
            raise ValueError("Mixed cohort metadata.")
        rate = float(row["value"])
        if not math.isfinite(rate) or rate < 0 or (source != "adac" and rate > 100):
            raise ValueError("Invalid published rate.")
        point = [index, label, rate]
        if source != "adac":
            if row["mileage_basis"] != "mean_odometer":
                raise ValueError("Expected a mean odometer reading.")
            point.append(number(cell=row["mileage_km"]) if row["mileage_km"] else None)
        if source == "traficom":
            n = number(cell=row["sample_size"], minimum=1)
            x = number(cell=row["event_count"])
            if x > n or abs(x * 100 / n - rate) > 0.0500001:
                raise ValueError("Failure counts and published percentage disagree.")
            point.extend([n, x])
        elif row["sample_size"] or row["event_count"]:
            raise ValueError(
                "New count data: review the source-specific interval method."
            )
        context["points"].append(point)
    if {group["s"] for group in groups.values()} != set(METRICS):
        raise ValueError("This edition requires ADAC, Traficom and TÜV.")
    return {
        "models": list(models.values()),
        "labels": list(labels),
        "contexts": list(groups.values()),
    }


def snapshot(*, directory: Path, catalogue: Path) -> dict:
    """Load the selected snapshot plus the reviewed model and price catalogues.

    Args:
        directory: Folder containing current.json and snapshots.
        catalogue: Packaged Best Cars data directory.

    Returns:
        Data required by the HTML; no complaint narratives or private paths.

    Raises:
        ValueError: For unsupported snapshots or inconsistent metadata.
    """
    pointer = json.loads(s=(directory / "current.json").read_text(encoding="utf-8"))
    folder = (directory / pointer["snapshot"]).resolve()
    if folder.parent != (directory / "snapshots").resolve():
        raise ValueError("Invalid snapshot directory.")
    manifest = json.loads(s=(folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported schema version.")
    evidence = checked_table(directory=folder, manifest=manifest, name="evidence")
    events = checked_table(directory=folder, manifest=manifest, name="events")
    if Counter(row["source_id"] for row in evidence) != manifest["source_counts"]:
        raise ValueError("Unexpected source counts.")
    data = pack(rows=evidence)
    data["date"] = datetime.fromisoformat(manifest["created_at"]).date().isoformat()
    data["sha"] = manifest["files"]["evidence"]["sha256"]
    data["counts"] = manifest["source_counts"]
    safety = Counter(
        (
            row["country"],
            row["make"],
            row["model"],
            row["model_year"],
            row["event_type"],
        )
        for row in events
        if row["source_id"] in {"nhtsa_recalls", "nhtsa_complaints"}
    )
    data["safety"] = [[*key, value] for key, value in sorted(safety.items())]
    for name, link in (("propulsion", "review_url"), ("repair_prices", "source_url")):
        with (catalogue / f"{name}.tsv").open(encoding="utf-8", newline="") as stream:
            data[name] = list(csv.DictReader(f=stream, delimiter="\t"))
        for row in data[name]:
            checked_url(url=row[link])
            if name == "repair_prices" and (
                row["currency"] != "GBP" or not 0 <= float(row["unit_cost_gbp"]) <= 1e7
            ):
                raise ValueError("Invalid repair price.")
    LOG.info("Verified %d rows in %d cohorts.", len(evidence), len(data["contexts"]))
    return data


def refresh(
    *, directory: Path, catalogue: Path, output: Path, template: Path = APP
) -> None:
    """Atomically replace only the HTML's embedded JSON, preserving the application.

    Args:
        directory: Saved Best Cars data directory.
        catalogue: Project source catalogue folder.
        output: HTML destination, which may be the template itself.
        template: Existing self-contained explorer.

    Raises:
        ValueError: For malformed inputs or an unsafe destination.
    """
    html = template.read_text(encoding="utf-8")
    if output.suffix.lower() != ".html" or html.count(OPEN) != 1:
        raise ValueError("Expected an HTML output and one snapshot marker.")
    before, after = html.split(OPEN)
    _, marker, tail = after.partition(CLOSE)
    if not marker:
        raise ValueError("Missing snapshot closing tag.")
    data = snapshot(directory=directory, catalogue=catalogue)
    encoded = json.dumps(
        obj=data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    encoded = (
        encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output.parent, encoding="utf-8", newline="\n", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            stream.write(before + OPEN + encoded + CLOSE + tail)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.chmod(mode=0o644)
            temp.replace(target=output)
        finally:
            temp.unlink(missing_ok=True)
    LOG.info("Saved %s, snapshot %s.", output, data["date"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "verified_data")
    parser.add_argument("--catalogue", type=Path, default=ROOT / "src/best_cars/data")
    parser.add_argument("--output", type=Path, default=APP)
    args = parser.parse_args()
    try:
        refresh(directory=args.data_dir, catalogue=args.catalogue, output=args.output)
    except (ValueError, OSError, TypeError, KeyError, csv.Error) as exc:
        parser.exit(status=1, message=f"Refresh failed: {exc}\n")
