"""Checks for the offline edition's release and refresh process."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from offline import refresh as app

DATA = app.ROOT / "verified_data"
CATALOGUE = app.ROOT / "src/best_cars/data"


class RefreshTests(unittest.TestCase):
    """Exercise the shipped snapshot, including failure and recovery cases."""

    @classmethod
    def setUpClass(cls) -> None:
        """Resolve the project's canonical evidence once for data checks."""
        pointer = json.loads(s=(DATA / "current.json").read_text(encoding="utf-8"))
        cls.folder = (DATA / pointer["snapshot"]).resolve()
        cls.manifest = json.loads(
            s=(cls.folder / "manifest.json").read_text(encoding="utf-8")
        )
        cls.rows = app.checked_table(
            directory=cls.folder, manifest=cls.manifest, name="evidence"
        )

    def test_round_trip(self) -> None:
        """Refresh twice without changing application code, metadata or rows."""
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "release.html"
            app.refresh(directory=DATA, catalogue=CATALOGUE, output=output)
            first = output.read_bytes()
            self.assertEqual(first, app.APP.read_bytes())
            app.refresh(
                directory=DATA, catalogue=CATALOGUE, template=output, output=output
            )
            self.assertEqual(output.read_bytes(), first)
            data = json.loads(s=first.decode().split(app.OPEN)[1].split(app.CLOSE)[0])
            self.assertEqual(data["sha"], self.manifest["files"]["evidence"]["sha256"])
            self.assertEqual(data["counts"], self.manifest["source_counts"])
            self.assertEqual(
                sum(len(c["points"]) for c in data["contexts"]), len(self.rows)
            )
            self.assertTrue(all(len(row) == 6 for row in data["safety"]))

    def test_invalid_table(self) -> None:
        """Reject tampering even when the shape looks correct."""
        item = dict(self.manifest["files"]["evidence"], sha256="0" * 64)
        for key, change in (("files", {"evidence": item}), ("evidence_rows", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                app.checked_table(
                    directory=self.folder,
                    manifest={**self.manifest, key: change},
                    name="evidence",
                )

    def test_invalid_evidence(self) -> None:
        """Do not confuse percentages with breakdown rates, or infer sample sizes."""
        row = next(r for r in self.rows if r["source_id"] == "traficom")
        for changes in (
            {"unit": "per_1000_vehicles"},
            {"sample_size": "0"},
            {"event_count": str(app.number(cell=row["sample_size"]) + 1)},
            {"model_id": ""},
            {"comparison_group": "unrecognised"},
            {"value": "nan"},
            {"mileage_basis": "median"},
            {"source_url": "javascript:alert(1)"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError) as exc:
                app.pack(rows=[{**row, **changes}])
            self.assertNotIn("requires ADAC", str(exc.exception))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            app.pack(rows=[row, row])
        with self.assertRaisesRegex(ValueError, "requires ADAC"):
            app.pack(rows=[row])

    def test_scalar_checks(self) -> None:
        """Accept decimal representations of integers, rejecting invalid cells and links."""
        self.assertEqual(app.number(cell="112.0"), 112)
        for value in ("1.5", "nan", "inf", "9007199254740992", "-1", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                app.number(cell=value)
        for value in (
            "data:text/plain,text",
            "http://example.org",
            "https://user@example.org",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                app.checked_url(url=value)

    def test_atomic_failure(self) -> None:
        """A bad path or template cannot replace an existing release."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "release.html"
            output.write_text(data="Previous version", encoding="utf-8")
            (root / "current.json").write_text(
                data='{"snapshot":"../elsewhere"}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "snapshot directory"):
                app.refresh(directory=root, catalogue=CATALOGUE, output=output)
            with self.assertRaisesRegex(ValueError, "snapshot marker"):
                app.refresh(
                    directory=DATA, catalogue=CATALOGUE, template=output, output=output
                )
            self.assertEqual(output.read_text(encoding="utf-8"), "Previous version")

    def test_escaped_labels(self) -> None:
        """Markup in a future model name stays within JSON and round-trips intact."""
        data = {"date": "2026-10-12", "label": "</script><b>R&D</b>"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(app, "snapshot", return_value=data),
        ):
            output = Path(tmp) / "release.html"
            app.refresh(directory=DATA, catalogue=CATALOGUE, output=output)
            body = (
                output.read_text(encoding="utf-8")
                .split(app.OPEN)[1]
                .split(app.CLOSE)[0]
            )
            self.assertNotIn("<", body)
            self.assertEqual(json.loads(s=body), data)
