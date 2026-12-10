"""--load-condition-path: reuse validated prior F/G instead of running Person B/A."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_pipeline import FIXTURE, ROOT, WORK


class LoadConditionPathTest(unittest.TestCase):
    def _run(self, command: list[str], env: dict) -> subprocess.CompletedProcess:
        return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)

    def test_loads_prior_f_and_g_and_rejects_mismatches(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            run_dir = Path(temp_dir)
            case_list = run_dir / "cases.json"
            literature = run_dir / "A_literature.json"
            case_list.write_text(json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            subprocess.run(
                [sys.executable, str(ROOT / "pipeline/run_prepare_literature.py"), "--profile", "example", "--output", str(literature)],
                cwd=ROOT, env=env, check=True, capture_output=True, text=True,
            )

            def pipeline(artifacts: Path, *extra: str) -> subprocess.CompletedProcess:
                return self._run(
                    [sys.executable, str(ROOT / "pipeline/run_pipeline.py"), "--profile", "example",
                     "--case-list", str(case_list), "--data-prefix-path", str(run_dir),
                     "--literature", str(literature), "--artifacts", str(artifacts), *extra],
                    env,
                )

            first = run_dir / "first"
            self.assertEqual(pipeline(first).returncode, 0)
            second = run_dir / "second"
            result = pipeline(second, "--load-condition-path", str(first))
            self.assertEqual(result.returncode, 0, result.stderr)
            case = "cases/example-case"
            for name in ("F_chunks.json", "G_queries.json"):
                self.assertEqual((first / case / name).read_bytes(), (second / case / name).read_bytes())
            manifest = json.loads((second / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["load_condition_path"], str(first.resolve()))
            statuses = {item["stage"]: item["execution_status"] for item in manifest["executions"]}
            self.assertEqual(statuses["knowledge_retrieval"], "loaded_existing_artifact")
            self.assertEqual(statuses["query_generation"], "loaded_existing_artifact")
            self.assertEqual(statuses["visual_filter"], "executed")

            # A chained load (loading from a directory that itself loaded F/G) is accepted.
            third = run_dir / "third"
            self.assertEqual(pipeline(third, "--load-condition-path", str(second)).returncode, 0)

            # Tampered producer is rejected before any case runs.
            g_path = first / case / "G_queries.json"
            original = g_path.read_bytes()
            tampered = json.loads(original)
            tampered["producer"] = "person-a/changed:9.9.9"
            g_path.write_text(json.dumps(tampered), encoding="utf-8")
            result = pipeline(run_dir / "bad-producer", "--load-condition-path", str(first))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("producer", result.stderr)
            self.assertFalse((run_dir / "bad-producer" / case / "G_queries.json").exists())
            g_path.write_bytes(original)

            # A different D (structured report) is rejected when the stage is reached.
            d_path = first / case / "D_dx_pairs.json"
            d_original = d_path.read_bytes()
            changed_d = json.loads(d_original)
            changed_d["artifact_id"] = "D-changed"
            d_path.write_text(json.dumps(changed_d), encoding="utf-8")
            result = pipeline(run_dir / "bad-d", "--load-condition-path", str(first))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("D.DxPairs differs", result.stderr)
            d_path.write_bytes(d_original)

            # Missing prior case directory is rejected.
            result = pipeline(run_dir / "bad-root", "--load-condition-path", str(run_dir))
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
