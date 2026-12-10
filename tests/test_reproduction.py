import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ecovideo import reproduction
from ecovideo.job_lock import job_lock


class ReproductionTest(unittest.TestCase):
    def test_worker_recovers_old_claim_and_uses_planned_context(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "claims"
            legacy.mkdir()
            (legacy / "video").symlink_to("exited-worker")
            base = {"seed": 42, "prompt": "a test", "chunks": 2, "prompt_switch": None}
            plan = {
                "context_frames": 6,
                "thresholds": {"bigsmall_threshold": 0.3, "spec_accept": 0.2, "spec_reject": 0.4},
                "cases": [{**base, "id": "video", "suite": "vbench", "modes": ["small-only"]}],
                "codec_cases": [{**base, "id": "codec", "context_frames": 9}],
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan))
            observed = {}

            def fake_job(kind, case, settings, backend, *unused):
                observed[case["id"]] = (settings.context_frames, backend.context_frames)
                (root / kind / case["id"]).mkdir()

            def fake_backend(*unused, context_frames):
                return SimpleNamespace(context_frames=context_frames)

            with patch.dict(sys.modules, {"ecovideo.backend": SimpleNamespace(Backend=fake_backend)}), \
                    patch.object(reproduction, "generate_job", side_effect=fake_job):
                reproduction.main([
                    "--plan", str(plan_path), "--worker", "retry", "--output", str(root),
                    "--upstream", "upstream", "--large", "large", "--small", "small", "--wan", "wan",
                ])

            self.assertEqual(observed, {"video": (6, 6), "codec": (9, 9)})

    def test_killing_worker_releases_job_lock(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case"
            worker = (
                "from pathlib import Path; import sys\n"
                "from ecovideo.job_lock import job_lock\n"
                "with job_lock(Path(sys.argv[1])) as acquired:\n"
                "    print(acquired, flush=True)\n"
                "    sys.stdin.readline()\n"
            )
            with subprocess.Popen([sys.executable, "-c", worker, str(path)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
                try:
                    self.assertEqual(process.stdout.readline().strip(), "True")
                    with job_lock(path) as acquired:
                        self.assertFalse(acquired)
                finally:
                    process.kill()
                    process.wait(timeout=5)
            with job_lock(path) as acquired:
                self.assertTrue(acquired)
            self.assertEqual(path.stat().st_mode & 0o666, 0o666)


if __name__ == "__main__":
    unittest.main()
