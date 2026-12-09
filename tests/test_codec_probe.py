from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ecovideo.codec_probe import run_probe
from ecovideo.latentduet import encode_residual


class CodecProbeTest(unittest.TestCase):
    def test_sweep_reuses_clean_target_history_and_counts_encoded_bytes(self):
        first = torch.arange(20, dtype=torch.bfloat16).reshape(1, 1, 1, 4, 5) / 8
        targets = (first, first + 1)
        calls = []

        def generate(backend, role, index, history, prompt):
            calls.append((role, index, tuple(history), prompt))
            if role == "large":
                return targets[index]
            return targets[index] - 0.125

        with TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output=Path(directory) / "case", chunks=2, seed=42, context_frames=3,
                prompt="first", prompt_switch={"chunk": 1, "prompt": "second"},
            )
            with patch("ecovideo.codec_probe.generate_role", side_effect=generate), redirect_stdout(StringIO()):
                summary = run_probe(None, args, [0, 0.2], case_id="test")
            rows = [json.loads(line) for line in (args.output / "chunks.jsonl").read_text().splitlines()]
            self.assertEqual(json.loads((args.output / "summary.json").read_text()), summary)

        self.assertEqual([(role, index, prompt) for role, index, _, prompt in calls], [
            ("small", 0, "first"), ("large", 0, "first"),
            ("small", 1, "second"), ("large", 1, "second"),
        ])
        self.assertEqual([len(history) for _, _, history, _ in calls], [0, 0, 1, 1])
        for _, _, history, _ in calls[2:]:
            self.assertIs(history[0], targets[0])

        self.assertEqual(summary["history_policy"], "full_14b_clean")
        self.assertEqual(summary["latent_values"], 40)
        for target, row in zip(targets, rows):
            unquantized, quantized = row["quantization_results"]
            self.assertEqual(unquantized["residual"]["latent_rmse"], 0)
            self.assertEqual(unquantized["full"]["latent_mae"], 0)
            self.assertEqual(quantized["quantization"], 0.2)
            self.assertEqual(quantized["full"]["payload_bytes"], len(encode_residual(target, 0.2)))
            self.assertGreater(quantized["full"]["latent_mae"], 0)
        pooled = summary["quantization_results"][1]
        self.assertEqual(pooled["residual"]["payload_bytes"], sum(
            row["quantization_results"][1]["residual"]["payload_bytes"] for row in rows
        ))
        self.assertAlmostEqual(pooled["full"]["latent_rmse"] ** 2, sum(
            row["quantization_results"][1]["full"]["latent_rmse"] ** 2 for row in rows
        ) / 2)


if __name__ == "__main__":
    unittest.main()
