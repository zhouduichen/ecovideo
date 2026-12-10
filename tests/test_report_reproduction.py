import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ecovideo.report_reproduction import validate_case


class ReproductionReportTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.thresholds = {"spec_accept": 0.1, "spec_reject": 0.3}

    def write_case(self, case, workflows):
        (self.path / "case.json").write_text(json.dumps({
            "case": case["id"], "order": case["modes"], "worker": "test-worker",
        }))
        for mode, (settings, rows) in workflows.items():
            output = self.path / mode
            output.mkdir(exist_ok=True)
            summary = {field: case[field] for field in ("prompt", "seed", "chunks", "prompt_switch")}
            summary.update(context_frames=3, frames=12 * case["chunks"] - 3,
                           generation_seconds=1.0, generation_and_decode_seconds=2.0, **settings)
            (output / "summary.json").write_text(json.dumps(summary))
            (output / "chunks.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
            (output / "sample.mp4").write_bytes(b"video")

    def test_report_checks_lookahead_before_counting_draft_reuse(self):
        case = {"id": "switch-test", "modes": ["spec-transition", "spec-overlap"], "chunks": 3,
                "seed": 42, "prompt": "first", "prompt_switch": {"chunk": 1, "prompt": "second"}}
        rows = [
            {"chunk": 0, "latent_sha256": "start", "route": "accept", "score": 0.05,
             "refine_steps": 0, "large_steps": 1, "small_steps": 4},
            {"chunk": 1, "latent_sha256": "changed", "route": "refine", "score": 0.2,
             "refine_steps": 3, "large_steps": 4, "small_steps": 4},
            {"chunk": 2, "latent_sha256": "end", "route": "accept", "score": 0.05,
             "refine_steps": 0, "large_steps": 1, "small_steps": 4},
        ]
        overlap = [
            {**rows[0], "draft_reused": False, "lookahead": "retained"},
            {**rows[1], "draft_reused": True, "lookahead": "discarded", "small_steps": 8},
            {**rows[2], "draft_reused": False, "lookahead": None},
        ]
        settings = {"workflow": "specwm", "spec_refinement": "transition"}
        workflows = {"spec-transition": ({**settings, "spec_overlap": False}, rows),
                     "spec-overlap": ({**settings, "spec_overlap": True}, overlap)}
        self.write_case(case, workflows)
        result = validate_case(self.path, case, self.thresholds)["modes"]["spec-overlap"]
        self.assertEqual((result["reused_drafts"], result["discarded_lookaheads"],
                          result["discarded_drafts_executed"]), (1, 1, 1))

        for index, field, value, message in (
            (0, "draft_reused", True, "draft reuse"),
            (1, "draft_reused", 1, "draft reuse"),
            (2, "lookahead", "retained", "lookahead disposition"),
        ):
            with self.subTest(chunk=index, field=field, value=value):
                previous = overlap[index][field]
                overlap[index][field] = value
                self.write_case(case, workflows)
                with self.assertRaisesRegex(ValueError, message):
                    validate_case(self.path, case, self.thresholds)
                overlap[index][field] = previous

        with self.assertRaisesRegex(ValueError, "Missing serial SpecWM control"):
            validate_case(self.path, {**case, "modes": ["spec-overlap"]}, self.thresholds)

    def test_single_chunk_late_plan_uses_opening_chunk(self):
        case = {"id": "one-chunk", "modes": ["planner-late"], "chunks": 1,
                "prompt": "first", "seed": 42, "prompt_switch": None}
        self.write_case(case, {"planner-late": ({"workflow": "bigsmall-fast"}, [
            {"chunk": 0, "route": "opening", "large_steps": 4, "small_steps": 0},
        ])})
        result = validate_case(self.path, case, self.thresholds)["modes"]["planner-late"]
        self.assertEqual(result["target_steps"], 4)
