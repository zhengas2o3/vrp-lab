import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from vrp_lab.cli import main
from vrp_lab.core import generate_instance, save_instance


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def test_demo_runs_and_reports_methods(self):
        code, out, _ = run_cli(["demo", "--customers", "8", "--seed", "42"])
        self.assertEqual(code, 0)
        for word in ("nearest", "savings", "sweep", "exact", "best solution"):
            self.assertIn(word, out)

    def test_demo_json(self):
        code, out, _ = run_cli(["demo", "--customers", "6", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIn("best", payload)
        self.assertTrue(payload["best"]["feasible"])
        self.assertEqual(len(payload["instance"]["customers"]), 6)

    def test_generate_outputs_json(self):
        code, out, _ = run_cli(
            ["generate", "--customers", "5", "--capacity", "20", "--seed", "3"]
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["capacity"], 20.0)
        self.assertEqual(len(data["customers"]), 5)
        self.assertEqual(data["depot"], [50.0, 50.0])

    def test_generate_to_file_then_solve(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "inst.json")
            code, out, _ = run_cli(
                ["generate", "--customers", "8", "--seed", "3", "-o", path]
            )
            self.assertEqual(code, 0)
            self.assertIn("written to", out)
            code, out, _ = run_cli(["solve", path, "--method", "savings", "--improve"])
            self.assertEqual(code, 0)
            self.assertIn("savings+improve", out)
            self.assertIn("feasible: yes", out)

    def test_solve_exact_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inst.json"
            save_instance(generate_instance(6, capacity=20, seed=2), path)
            code, out, _ = run_cli(
                ["solve", str(path), "--method", "exact", "--json"]
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["solution"]["method"], "exact")
            self.assertTrue(payload["solution"]["feasible"])

    def test_solve_exact_too_large_is_clean_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inst.json"
            save_instance(generate_instance(12, capacity=30, seed=2), path)
            code, _out, err = run_cli(["solve", str(path), "--method", "exact"])
            self.assertEqual(code, 2)
            self.assertIn("error:", err)

    def test_solve_missing_file_is_clean_error(self):
        code, _out, err = run_cli(["solve", "/nonexistent/instance.json"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_compare_generated(self):
        code, out, _ = run_cli(["compare", "--customers", "10", "--seed", "1"])
        self.assertEqual(code, 0)
        self.assertIn("savings+improve", out)
        self.assertIn("best solution", out)

    def test_compare_file_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inst.json"
            save_instance(generate_instance(6, capacity=20, seed=2), path)
            code, out, _ = run_cli(["compare", str(path), "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            methods = [r["method"] for r in payload["results"]]
            self.assertIn("exact", methods)
            # Exact is a lower bound on every heuristic cost.
            exact_cost = payload["results"][-1]["cost"]
            for result in payload["results"]:
                self.assertGreaterEqual(result["cost"] + 1e-9, exact_cost)

    def test_compare_no_improve(self):
        code, out, _ = run_cli(
            ["compare", "--customers", "10", "--seed", "1", "--no-improve"]
        )
        self.assertEqual(code, 0)
        self.assertNotIn("+improve", out)


if __name__ == "__main__":
    unittest.main()
