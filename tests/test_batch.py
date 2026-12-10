import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from ecovideo.batch import evaluate, publish
from ecovideo.run import WORKFLOWS


class BatchTest(TestCase):
    def test_fresh_evaluation_publishes_case_status(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            publish(output / "thresholds.json", {
                "spec_accept": 0.1,
                "spec_reject": 0.2,
                "bigsmall_threshold": 0.3,
            })
            args = SimpleNamespace(output=output)
            suite = {"evaluation": [{"prompt": "scene"}], "seeds": [42]}
            with patch("ecovideo.batch.run_workflow") as run_workflow:
                evaluate(args, suite, SimpleNamespace(), {}, "worker")

            self.assertEqual(run_workflow.call_count, len(WORKFLOWS))
            status = output / "case-status" / "prompt-01-seed-42.json"
            self.assertEqual(json.loads(status.read_text(encoding="utf-8")), {
                "worker": "worker",
                "status": "complete",
                "workflows": list(WORKFLOWS),
            })
