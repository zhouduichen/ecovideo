import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ecovideo.job_lock import job_lock
from ecovideo.score_quality import WORKFLOWS, run


class ScoreQueueTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.args = SimpleNamespace(source=root / "source", output=root / "run", worker="replacement",
                                    wait_seconds=0, max_cases=0)
        self.case = "case-one"
        for workflow in WORKFLOWS:
            mode = self.args.source / "evaluation" / self.case / workflow
            mode.mkdir(parents=True)
            (mode / "summary.json").write_text("{}", encoding="utf-8")
        prepared = self.args.output / "prepared" / self.case
        prepared.mkdir(parents=True)
        (prepared / "ready.json").touch()

    def test_recovers_unpublished_scores_and_reuses_published_result(self):
        claims = self.args.output / "quality-claims"
        claims.mkdir()
        (claims / self.case).symlink_to("old-worker")
        quality = self.args.output / "quality"
        quality.mkdir()
        result = quality / f"{self.case}.json"
        result.with_suffix(".tmp").write_text('{"status"', encoding="utf-8")
        with patch("ecovideo.score_quality.Scorer") as scorer:
            scorer.return_value.score.return_value = {"clip_mean": 1}
            run(self.args)
            run(self.args)
        self.assertEqual(scorer.call_count, 1)
        self.assertEqual(scorer.return_value.score.call_count, len(WORKFLOWS))
        record = json.loads(result.read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["worker"], self.args.worker)
        self.assertEqual(set(record["videos"]), set(WORKFLOWS))

    def test_live_lock_does_not_count_as_a_finished_case(self):
        locks = self.args.output / "quality-locks"
        locks.mkdir()
        with patch("ecovideo.score_quality.Scorer") as scorer, job_lock(locks / self.case) as acquired:
            self.assertTrue(acquired)
            with self.assertRaisesRegex(TimeoutError, "active scoring cases"):
                run(self.args)
        scorer.assert_not_called()
        self.assertFalse((self.args.output / "quality" / f"{self.case}.json").exists())
