import socket
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ecovideo.benchmark_timing import run_timing
from ecovideo.bigsmall import BigSmall
from ecovideo.duet_stream import Channel, play_stream, serve_stream, wait_for_cloud
from ecovideo.latentduet import encode_residual
from ecovideo.run import prompt_for_chunk
from ecovideo.specwm import SpecWM


class Session:
    def __init__(self, value):
        self.value = value

    def sigma(self, step):
        return (1.0, 0.9375, 0.833333, 0.625)[step]

    def noise(self, step):
        return torch.zeros((1, 1, 1, 4, 4))

    def predict(self, noisy, step):
        return torch.full_like(noisy, self.value + step)

    def renoise(self, clean, step):
        return clean.clone()


class Backend:
    def open(self, role, index, history, prompt):
        prefix = history[-1].flatten()[0].item() if history else 0
        return Session(prefix + index + len(prompt) + (5 if role == "large" else 0))


class WorkflowStateTest(unittest.TestCase):
    def test_plan_position_control_uses_the_same_large_and_small_budgets(self):
        timings = []
        for plan_at in (0, 6):
            workflow = BigSmall(fast=True, plan_at=plan_at)
            history = []
            large_steps, small_steps = [], []
            for index in range(7):
                latent, row = workflow.generate_chunk(Backend(), index, history, "scene")
                history.append(latent)
                large_steps.append(row["large_steps"])
                small_steps.append(row["small_steps"])
            timings.append(large_steps)
            self.assertEqual((sum(large_steps), sum(small_steps)), (4, 24))
        self.assertEqual(timings, [[4, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 4]])

    def test_prompt_schedule_preserves_old_format_and_activates_every_change(self):
        switches = [{"chunk": 1, "prompt": "second"}, {"chunk": 3, "prompt": "third"}]
        self.assertEqual([prompt_for_chunk("first", switches, i) for i in range(4)],
                         ["first", "second", "second", "third"])
        self.assertEqual(prompt_for_chunk("first", switches[0], 3), "second")
        self.assertEqual(prompt_for_chunk("first", None, 3), "first")

    def test_timing_runs_lookahead_through_a_prompt_switch(self):
        settings = SimpleNamespace(
            chunks=7, seed=42, context_frames=3, prompt="first",
            prompt_switch={"chunk": 1, "prompt": "different"}, spec_overlap=True,
            spec_refine_steps=1, spec_force="accept", spec_transition_refinement=False,
            spec_accept=None, spec_reject=None,
        )

        class TimingBackend(Backend):
            def decode(self, history):
                self.switched_value = history[1].flatten()[0].item()
                return torch.zeros(1, 81)

        backend = TimingBackend()
        result = run_timing(settings, "specwm", backend, [], torch)
        self.assertEqual(backend.switched_value, 21)
        self.assertEqual([row["draft_reused"] for row in result["chunk_timings"]], [False] + [True] * 6)

    def test_counts_completed_discarded_lookahead(self):
        class CompletedExecutor:
            def submit(self, function, *args):
                future = Future()
                future.set_result(function(*args))
                return future

            def shutdown(self, **kwargs):
                pass

        with patch("ecovideo.specwm.ThreadPoolExecutor", return_value=CompletedExecutor()):
            workflow = SpecWM(forced="refine", overlap=True)
        try:
            latent, first = workflow.generate_chunk(Backend(), 0, [], "first", next_prompt="second")
            _, second = workflow.generate_chunk(Backend(), 1, [latent], "second")
        finally:
            workflow.close()
        self.assertEqual(first["lookahead"], "discarded")
        self.assertEqual((first["small_steps"], second["small_steps"]), (8, 4))

    def test_lookahead_preserves_only_the_accepted_history(self):
        prompts = ("first", "different", "different")
        for route in ("accept", "refine", "reject"):
            with self.subTest(route=route):
                serial, overlap = SpecWM(forced=route), SpecWM(forced=route, overlap=True)
                expected_history, history = [], []
                try:
                    for index, prompt in enumerate(prompts):
                        expected, _ = serial.generate_chunk(Backend(), index, expected_history, prompt)
                        next_prompt = prompts[index + 1] if index + 1 < len(prompts) else None
                        latent, log = overlap.generate_chunk(Backend(), index, history, prompt, next_prompt=next_prompt)
                        self.assertTrue(torch.equal(latent, expected))
                        self.assertEqual(log["draft_reused"], index > 0 and route == "accept")
                        if next_prompt is not None:
                            self.assertEqual(log["lookahead"], "retained" if route == "accept" else "discarded")
                        expected_history.append(expected)
                        history.append(latent)
                finally:
                    overlap.close()

    def test_burst_fallback_replays_commits_after_rejected_lookahead(self):
        serial = SpecWM(threshold=0.01, reject_threshold=0.02)
        overlap = SpecWM(threshold=0.01, reject_threshold=0.02, overlap=True)
        histories = ([], [])
        routes = []
        try:
            for index in range(7):
                draft, _ = serial.generate_chunk(Backend(), index, histories[0], "scene")
                chosen, log = overlap.generate_chunk(Backend(), index, histories[1], "scene", next_prompt="scene")
                self.assertTrue(torch.equal(chosen, draft))
                self.assertFalse(log.get("draft_reused", False))
                routes.append(log["route"])
                histories[0].append(draft)
                histories[1].append(chosen)
        finally:
            overlap.close()
        self.assertEqual(routes, ["reject", "reject"] + ["target-only"] * 4 + ["reject"])

    def test_transition_refinement_follows_chunk_positions(self):
        prompts = ("first",) * 3 + ("second",) * 7 + ("third",) * 3
        offsets = (2, 0, 2, 2, 2, 2, 10, 10, 2, 2, 2, 2, 2)
        expected = [
            ("refine", 3, 4), ("accept", 0, 1), ("refine", 1, 1),
            ("refine", 3, 4), ("refine", 2, 3), ("refine", 1, 1),
            ("reject", 0, 5), ("reject", 0, 5),
            ("target-only", 0, 4), ("target-only", 0, 4),
            ("target-only", 0, 4), ("target-only", 0, 4), ("refine", 1, 1),
        ]

        class ControlledBackend:
            def open(self, role, index, history, prompt):
                return Session(7 + (offsets[index] if role == "large" else 0))

        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                workflow = SpecWM(threshold=0.1, reject_threshold=0.4,
                                  adaptive_refinement=True, overlap=overlap)
                actual, history = [], []
                try:
                    for index, prompt in enumerate(prompts):
                        next_prompt = prompts[index + 1] if index + 1 < len(prompts) else None
                        latent, metrics = workflow.generate_chunk(
                            ControlledBackend(), index, history, prompt, next_prompt=next_prompt,
                        )
                        history.append(latent)
                        actual.append((metrics["route"], metrics["refine_steps"], metrics["large_steps"]))
                finally:
                    workflow.close()
                self.assertEqual(actual, expected)

    def test_late_and_dropped_corrections_recover_the_same_history(self):
        config = {"prompt": "scene", "chunks": 4, "seed": 42, "context_frames": 3, "quantization": 0.1}
        edge_trace, cloud_trace = [], []
        edge, cloud = socket.socketpair()
        with edge, cloud, ThreadPoolExecutor(max_workers=1) as pool:
            edge.settimeout(8)
            cloud.settimeout(8)
            task = pool.submit(serve_stream, Channel(cloud), Backend(), config, cloud_trace.append,
                               delays={1: 1.0}, drops={2})
            edge_history = play_stream(Channel(edge), Backend(), config, 0.5, edge_trace.append)
            cloud_history = task.result(timeout=8)
        self.assertEqual([row["route"] for row in cloud_trace], ["corrected", "fallback", "fallback", "corrected"])
        self.assertEqual([row["chunk"] for row in edge_trace if row.get("event") == "discarded"], [1])
        self.assertEqual(edge_trace[-1]["event"], "shared_history_verified")
        self.assertTrue(all(torch.equal(edge, cloud) for edge, cloud in zip(edge_history, cloud_history)))

    def test_connection_loss_finishes_the_edge_stream(self):
        config = {"prompt": "scene", "chunks": 3, "seed": 42, "context_frames": 3, "quantization": 0.1}
        trace = []
        edge, cloud = socket.socketpair()

        def drop_connection():
            with cloud:
                peer = Channel(cloud)
                self.assertEqual(peer.receive()[0]["kind"], "hello")
                peer.send({"kind": "ready"})
                self.assertEqual(peer.receive()[0]["kind"], "request")

        with edge, ThreadPoolExecutor(max_workers=1) as pool:
            edge.settimeout(8)
            task = pool.submit(drop_connection)
            history = play_stream(Channel(edge), Backend(), config, 0.5, trace.append)
            task.result(timeout=8)
        self.assertEqual(len(history), 3)
        self.assertEqual([row["route"] for row in trace if "route" in row], ["fallback"] * 3)
        self.assertEqual(trace[-1]["event"], "local_history_complete")

    def test_tcp_prompt_switch_is_applied_to_both_models(self):
        config = {"prompt": "first", "prompt_switch": {"chunk": 1, "prompt": "second"},
                  "chunks": 3, "seed": 42, "context_frames": 3, "quantization": 0.1}

        class RecordingBackend(Backend):
            def __init__(self):
                self.prompts = []

            def open(self, role, index, history, prompt):
                self.prompts.append((role, index, prompt))
                return super().open(role, index, history, prompt)

        edge_backend, cloud_backend = RecordingBackend(), RecordingBackend()
        edge_log = []
        edge, cloud = socket.socketpair()
        with edge, cloud, ThreadPoolExecutor(max_workers=1) as pool:
            edge.settimeout(5)
            cloud.settimeout(5)
            server = pool.submit(serve_stream, Channel(cloud), cloud_backend, config,
                                 lambda row: None, delays={}, drops=set())
            play_stream(Channel(edge), edge_backend, config, 2, edge_log.append)
            server.result(timeout=5)
        expected = list(enumerate(("first", "second", "second")))
        self.assertEqual([(index, prompt) for _, index, prompt in edge_backend.prompts], expected)
        for role in ("small", "large"):
            self.assertEqual([(index, prompt) for name, index, prompt in cloud_backend.prompts if name == role], expected)
        self.assertEqual(edge_log[-1]["event"], "shared_history_verified")

    def test_rejects_nonfinite_commits_and_quantizer_overflow(self):
        class NonfiniteBackend:
            def open(self, role, index, history, prompt):
                return Session(float("nan"))

        config = {"prompt": "first", "chunks": 1, "quantization": 0.0}
        with self.assertRaisesRegex(ValueError, "non-finite latent"):
            play_stream(None, NonfiniteBackend(), config, 1, lambda row: None)
        residual = torch.zeros(1, 1, 1, 4, 8)
        residual[..., 4:] = 1
        with self.assertRaisesRegex(ValueError, "finite 32-bit"):
            encode_residual(residual, 1e-60)

    def test_unreachable_cloud_uses_local_generation_from_first_chunk(self):
        config = {"prompt": "scene", "chunks": 3, "seed": 42, "context_frames": 3, "quantization": 0.1}
        trace = []
        history = play_stream(None, Backend(), config, 0.5, trace.append)
        self.assertEqual(len(history), 3)
        self.assertEqual(trace[0], {"event": "cloud_disconnected", "current_chunk": 0})
        self.assertEqual([row["route"] for row in trace if "route" in row], ["fallback"] * 3)
        self.assertEqual(trace[-1]["event"], "local_history_complete")

    def test_cloud_handshake_timeout_uses_local_generation(self):
        config = {"prompt": "scene", "chunks": 1, "seed": 42, "context_frames": 3, "quantization": 0.1}
        trace = []
        edge, cloud = socket.socketpair()
        with edge, cloud:
            edge.settimeout(1)
            history = play_stream(Channel(edge), Backend(), config, 0.05, trace.append)
            self.assertEqual(edge.gettimeout(), 1)
        self.assertEqual(len(history), 1)
        self.assertEqual(trace[0], {"event": "cloud_disconnected", "current_chunk": 0})
        self.assertEqual(trace[1]["route"], "fallback")

    def test_rendezvous_reads_only_a_complete_listening_event(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "stream.jsonl"
            log.write_text('{"event":"listening", "port":42861', encoding="utf-8")
            with self.assertRaises(TimeoutError):
                wait_for_cloud(log, 0.02)
            with log.open("a", encoding="utf-8") as file:
                file.write("}\n")
            self.assertEqual(wait_for_cloud(log, 1), 42861)


if __name__ == "__main__":
    unittest.main()
