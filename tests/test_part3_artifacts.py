"""Verification tests for Part 3 Service & Dashboard artifacts."""

from __future__ import annotations

import json
import math
import py_compile
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ACTION_COSTS = {
    "NO_ACTION": 0,
    "CONTACT_CUSTOMER": 5,
    "REASSIGN_DRIVER": 15,
    "OFFER_INCENTIVE": 30,
}


class TestPart3ServiceAndDashboard(unittest.TestCase):
    """Validate Part 3 service, Dockerfile, summary.json, and dashboard."""

    def test_dashboard_app_complete_and_no_todos(self) -> None:
        app_path = ROOT / "dashboard" / "app.py"
        self.assertTrue(app_path.exists())
        src = app_path.read_text(encoding="utf-8")
        self.assertNotIn("TODO", src)
        self.assertNotIn("http://", src)
        self.assertNotIn("https://", src)
        py_compile.compile(str(app_path), doraise=True)

    def test_summary_json_matches_decisions_csv(self) -> None:
        dec_path = ROOT / "decisions.csv"
        summ_path = ROOT / "dashboard" / "summary.json"
        self.assertTrue(dec_path.exists())
        self.assertTrue(summ_path.exists())

        dec = pd.read_csv(dec_path)
        summ = json.loads(summ_path.read_text(encoding="utf-8"))

        n = len(dec)
        self.assertEqual(summ["n_requests"], n)
        self.assertEqual(summ["capacity"], int(math.floor(0.15 * n + 1e-9)))
        self.assertAlmostEqual(summ["budget"], 3.0 * n, places=4)

        counts = dec["action"].value_counts().to_dict()
        for act in ACTION_COSTS:
            self.assertEqual(summ["actions_by_type"][act], int(counts.get(act, 0)))

        expected_actions = int((dec["action"] != "NO_ACTION").sum())
        expected_cost = float(dec["action"].map(ACTION_COSTS).sum())
        expected_benefit = float(dec["est_benefit"].sum())

        self.assertEqual(summ["n_actions"], expected_actions)
        self.assertAlmostEqual(summ["total_cost"], expected_cost, places=2)
        self.assertAlmostEqual(summ["est_benefit_total"], expected_benefit, places=1)
        self.assertIn("simulated", summ.get("note", "").lower())

    def test_dockerfile_and_requirements_pass_submission_rules(self) -> None:
        checker_path = ROOT / "data" / "raw" / "common" / "check_submission.py"
        if not checker_path.exists():
            self.skipTest("check_submission.py not found under data/raw/common.")
        import importlib.util

        spec = importlib.util.spec_from_file_location("check_submission", checker_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)

        df_text = (ROOT / "service" / "Dockerfile").read_text(encoding="utf-8")
        req_text = (ROOT / "service" / "requirements.txt").read_text(encoding="utf-8")
        self.assertEqual(mod.dockerfile_problems(df_text), [])
        self.assertEqual(mod.requirements_problems(req_text), [])

    def test_dashboard_png_valid_when_present(self) -> None:
        png_path = ROOT / "dashboard" / "dashboard.png"
        if not png_path.exists():
            self.skipTest("dashboard/dashboard.png not generated yet.")
        raw = png_path.read_bytes()
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(raw), 10_000)


if __name__ == "__main__":
    unittest.main()
