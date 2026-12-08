from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from math import isfinite

from .sampling import generate


_STEP_COUNT = 4
_FINAL_STAGE = _STEP_COUNT - 1
_FORCED_ROUTES = {
    "a": "accept",
    "accept": "accept",
    "f": "refine",
    "refine": "refine",
    "r": "reject",
    "reject": "reject",
    "t": "target-only",
    "target-only": "target-only",
}


def _aligned_prediction(draft_trace, target_sigma):
    """Interpolate clean draft predictions on the target's noise grid."""
    lower_sigma, lower = draft_trace[0]
    if target_sigma <= lower_sigma:
        return lower
    for upper_sigma, upper in draft_trace[1:]:
        if target_sigma == upper_sigma:
            return upper
        if target_sigma < upper_sigma:
            fraction = (target_sigma - lower_sigma) / (upper_sigma - lower_sigma)
            return lower.float().lerp(upper.float(), fraction).to(dtype=lower.dtype)
        lower_sigma, lower = upper_sigma, upper
    return lower


class SpecWM:
    """Route each draft through one probe and optionally refine or regenerate."""

    def __init__(
        self,
        threshold: float = 0.2381,
        reject_threshold: float = 0.2704,
        refine_steps: int = 1,
        adaptive_refinement: bool = False,
        forced: str | None = None,
        overlap: bool = False,
    ):
        if not isfinite(reject_threshold) or not 0 <= threshold < reject_threshold:
            raise ValueError("SpecWM requires 0 <= threshold < reject_threshold")
        if refine_steps not in (1, 2, 3):
            raise ValueError("SpecWM supports 1, 2, or 3 refinement steps")
        if forced is not None:
            forced = _FORCED_ROUTES.get(forced.lower().replace("_", "-"))
            if forced is None:
                raise ValueError("SpecWM forced route must be accept, refine, reject, or target-only")
        self.threshold = threshold
        self.reject_threshold = reject_threshold
        self.refine_steps = refine_steps
        self.adaptive_refinement = adaptive_refinement
        self.forced = forced
        self._last_prompt = None
        self._transition_index = 0
        self._reject_streak = 0
        self._fallback_remaining = 0
        self._executor = ThreadPoolExecutor(max_workers=1) if overlap else None
        self._pending = None

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _draft(backend, index, history, prompt):
        draft_session = backend.open("small", index, history, prompt)
        draft, predictions = generate(draft_session)
        trace = sorted(
            [(draft_session.sigma(stage), prediction) for stage, prediction in enumerate(predictions)],
            key=lambda item: item[0],
        )
        return draft, trace

    def generate_chunk(self, backend, index, history, prompt, *, next_prompt=None):
        if index == 0:
            self._reject_streak = 0
            self._fallback_remaining = 0
        if self.adaptive_refinement and (index == 0 or prompt != self._last_prompt):
            self._last_prompt = prompt
            self._transition_index = index

        if self._fallback_remaining or self.forced == "target-only":
            target = backend.open("large", index, history, prompt)
            latent, _ = generate(target)
            if self._fallback_remaining:
                self._fallback_remaining -= 1
            return latent, {
                "route": "target-only",
                "score": None,
                "refine_steps": 0,
                "large_steps": _STEP_COUNT,
                "small_steps": 0,
            }

        reused = self._pending is not None
        if reused:
            draft, draft_trace = self._pending.result()
            self._pending = None
        else:
            draft, draft_trace = self._draft(backend, index, history, prompt)

        lookahead = None
        if self._executor is not None and next_prompt is not None:
            tentative = (*history, draft.detach().cpu())
            lookahead = self._executor.submit(self._draft, backend, index + 1, tentative, next_prompt)

        target = backend.open("large", index, history, prompt)
        aligned = _aligned_prediction(draft_trace, target.sigma(_FINAL_STAGE))
        verified = target.predict(target.renoise(aligned, _FINAL_STAGE), _FINAL_STAGE)
        verified_float = verified.cpu().float()
        difference = draft.cpu().float() - verified_float
        score = (difference.abs().sum() / (verified_float.abs().sum() + 1e-6)).item()
        if not isfinite(score):
            raise RuntimeError(f"SpecWM probe score is non-finite for chunk {index}")

        route = self.forced
        if route is None:
            if score < self.threshold:
                route = "accept"
            elif score < self.reject_threshold:
                route = "refine"
            else:
                route = "reject"

        refinement = 0
        if route == "refine":
            refinement = self.refine_steps
            if self.adaptive_refinement:
                refinement = max(1, 3 - (index - self._transition_index))

        large_steps = 1
        if route == "accept":
            latent = draft
        elif refinement == 1:
            latent = verified
        else:
            # The probe may have written temporary state into the target cache.
            target = backend.open("large", index, history, prompt)
            if route == "reject":
                latent, _ = generate(target)
                large_steps += _STEP_COUNT
            else:
                entry = _STEP_COUNT - refinement
                aligned = _aligned_prediction(draft_trace, target.sigma(entry))
                latent, _ = generate(target, start_at=entry, noisy=target.renoise(aligned, entry))
                large_steps += refinement

        self._reject_streak = self._reject_streak + 1 if route == "reject" else 0
        if self._reject_streak == 2 and self.forced is None:
            self._fallback_remaining = 4
            self._reject_streak = 0
        disposition = None
        small_steps = _STEP_COUNT
        if lookahead is not None:
            if route == "accept":
                self._pending = lookahead
                disposition = "retained"
            else:
                # The next call rebuilds KV from the actual committed prefix.
                if not lookahead.cancel():
                    lookahead.result()
                    small_steps += _STEP_COUNT
                disposition = "discarded"
        return latent, {
            "route": route,
            "score": score,
            "refine_steps": refinement,
            "large_steps": large_steps,
            "small_steps": small_steps,
            "draft_reused": reused,
            "lookahead": disposition,
        }
