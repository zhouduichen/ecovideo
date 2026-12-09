"""Chunk-level planner/renderer scheduling for BigSmall."""

import math

import torch
import torch.nn.functional as functional

from .sampling import generate


def change_score(previous, current):
    """Average pooled residual after matching nearby spatial latents."""
    previous = previous.to(device=current.device, dtype=torch.float32)
    current = current.float()
    channels, height, width = current.shape[-3:]
    current = current.reshape(-1, channels, height, width)
    previous = previous.reshape_as(current)
    padded = functional.pad(previous, (2, 2, 2, 2), mode="replicate")
    best = None
    for top in range(5):
        for left in range(5):
            shifted = padded[..., top:top + height, left:left + width]
            distance = (current - shifted).abs().mean(dim=-3)
            best = distance if best is None else torch.minimum(best, distance)
    pooled = functional.max_pool2d(best.reshape(-1, 1, height, width), 3, 1, 1)
    return pooled.mean().item()


class BigSmall:
    """Allocate the large model to the opening chunk and selective sketches."""

    def __init__(self, fast=False, threshold=0.35, max_skips=2, plan_at=0):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if max_skips < 1:
            raise ValueError("max_skips must be at least one")
        if plan_at < 0 or (plan_at and not fast):
            raise ValueError("Moving the planning chunk requires fast mode and a nonnegative index")
        self.fast = fast
        self.plan_at = plan_at
        self.threshold = threshold
        self.max_skips = max_skips
        self._skips = 0
        self._prompt = None
        self._sketch_until = -1

    def generate_chunk(self, backend, index, history, prompt):
        score = None
        if index == 0:
            self._skips = 0
            self._sketch_until = -1
        if index == self.plan_at:
            budget, reason = 4, "late_plan" if index else "opening"
        elif self.fast:
            budget, reason = 0, "fast"
        else:
            if prompt != self._prompt:
                self._sketch_until = index + 1
            if index == 1:
                budget, reason = 1, "first_sketch"
            elif index <= self._sketch_until:
                budget, reason = 1, "prompt_switch"
            else:
                score = change_score(history[-2], history[-1])
                if score >= self.threshold:
                    budget, reason = 1, "change"
                elif self._skips >= self.max_skips:
                    budget, reason = 1, "skip_limit"
                else:
                    budget, reason = 0, "unchanged"

        if budget == 4:
            planner = backend.open("large", index, history, prompt)
            latent, _ = generate(planner)
        elif budget == 1:
            planner = backend.open("large", index, history, prompt)
            sketch = planner.predict(planner.noise(0), 0)
            renderer = backend.open("small", index, history, prompt)
            latent, _ = generate(renderer, start_at=1, noisy=renderer.renoise(sketch, 1))
        else:
            renderer = backend.open("small", index, history, prompt)
            latent, _ = generate(renderer)

        self._prompt = prompt
        self._skips = self._skips + 1 if budget == 0 else 0
        return latent, {
            "route": reason,
            "change_score": score,
            "large_steps": budget,
            "small_steps": 4 - budget,
        }
