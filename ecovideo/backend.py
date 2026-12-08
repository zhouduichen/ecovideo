"""Krea and Self-Forcing inference using one committed-latent history."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Mapping, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import torch
from safetensors.torch import load_file


FRAMES_PER_CHUNK = 3
TOKENS_PER_FRAME = 1560
CHUNK_SHAPE = (1, FRAMES_PER_CHUNK, 16, 60, 104)
# Four nonzero levels from the shift-5 Wan schedule, before the clean cache pass.
SIGMAS = (1.0, 0.9375, 5.0 / 6.0, 0.625)


def _load_weights(path: Path) -> Mapping[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return load_file(path, device="cpu")
    with path.open("rb") as checkpoint:
        # PyTorch's zip format can map storages on demand. For DMD this avoids
        # reading the unused non-EMA generator from shared storage.
        mmap_checkpoint = checkpoint.read(4) == b"PK\x03\x04"
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap_checkpoint)


def _load_causal_module() -> ModuleType:
    name = "torch.nn.attention.flex_attention"
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        importlib.import_module("wan.modules")

        def unavailable(*args, **kwargs):
            raise RuntimeError("This Krea path needs FlexAttention from PyTorch 2.5 or newer")

        # PyTorch 2.4 still supports the SDPA path used for each cached chunk.
        # Only the upstream module import needs these otherwise unused symbols.
        compatibility = ModuleType(name)
        compatibility.__spec__ = ModuleSpec(name, loader=None)
        compatibility.BlockMask = type("BlockMask", (), {})
        compatibility.create_block_mask = unavailable
        compatibility.flex_attention = unavailable
        sys.modules[name] = compatibility
        try:
            return importlib.import_module("wan.modules.causal_model")
        finally:
            del sys.modules[name]
    return importlib.import_module("wan.modules.causal_model")


class _Model:
    def __init__(
        self, model: torch.nn.Module, device: torch.device, context_frames: int
    ) -> None:
        self.model = model
        self.device = device
        self.revision = 0
        cache_shape = (
            1,
            (context_frames + FRAMES_PER_CHUNK) * TOKENS_PER_FRAME,
            model.num_heads,
            model.dim // model.num_heads,
        )
        self.kv = [
            {
                "k": torch.empty(cache_shape, dtype=torch.bfloat16, device=device),
                "v": torch.empty(cache_shape, dtype=torch.bfloat16, device=device),
                "local_end_index": 0,
                "global_end_index": 0,
            }
            for _ in model.blocks
        ]

    def reset(self) -> None:
        self.revision += 1
        # The upstream forward reads only through the active end index.
        for cache in self.kv:
            cache["local_end_index"] = 0
            cache["global_end_index"] = 0

    def flow(
        self,
        latent: torch.Tensor,
        timestep: float,
        prompt: torch.Tensor,
        cross_attention: list[dict],
        start_frame: int,
    ) -> torch.Tensor:
        latent = latent.to(device=self.device, dtype=torch.bfloat16)
        t = torch.full(latent.shape[:2], timestep, device=self.device)
        with torch.cuda.device(self.device):
            result = self.model(
                latent.transpose(1, 2),
                t=t,
                context=prompt,
                seq_len=latent.shape[1] * TOKENS_PER_FRAME,
                kv_cache=self.kv,
                crossattn_cache=cross_attention,
                current_start=start_frame * TOKENS_PER_FRAME,
            )
        return result.transpose(1, 2)


class _Session:
    def __init__(
        self, model: _Model, index: int, seed: int, prompt: torch.Tensor
    ) -> None:
        self.model = model
        self.index = index
        self.seed = seed
        self.prompt = prompt.to(model.device)
        self.revision = model.revision
        self.cross_attention = [{"is_init": False} for _ in model.model.blocks]
        self.context_frames = 0

    def sigma(self, step: int) -> float:
        return SIGMAS[step]

    def noise(self, step: int = 0) -> torch.Tensor:
        # Reference noise is generated on CPU so another device can replay it.
        generator = torch.Generator(device="cpu")
        generator.manual_seed((self.seed + self.index * len(SIGMAS) + step) % 2**64)
        return torch.randn(CHUNK_SHAPE, generator=generator).to(
            device=self.model.device, dtype=torch.bfloat16
        )

    @torch.inference_mode()
    def predict(self, x_t: torch.Tensor, step: int) -> torch.Tensor:
        if self.revision != self.model.revision:
            raise RuntimeError("This role's KV cache now belongs to another chunk session")
        x_t = x_t.to(device=self.model.device, dtype=torch.bfloat16)
        sigma = self.sigma(step)
        flow = self.model.flow(
            x_t, sigma * 1000, self.prompt, self.cross_attention, self.context_frames
        )
        return (x_t.double() - sigma * flow.double()).to(x_t.dtype)

    def renoise(self, x0: torch.Tensor, step: int) -> torch.Tensor:
        noise = self.noise(step)
        sigma = self.sigma(step)
        if x0.is_cuda and x0.device != noise.device:
            # CPU staging avoids invalid peer-copy results on the L40/Torch 2.4 path.
            x0 = x0.cpu()
        clean = x0.to(device=noise.device, dtype=torch.float32)
        return ((1 - sigma) * clean + sigma * noise.float()).to(noise.dtype)

    def replay(self, history: torch.Tensor) -> None:
        for start in range(0, history.shape[1], FRAMES_PER_CHUNK):
            self.model.flow(
                history[:, start : start + FRAMES_PER_CHUNK],
                0,
                self.prompt,
                self.cross_attention,
                start,
            )
        self.context_frames = history.shape[1]


class Backend:
    """Frozen BF16 models with independent device-local mutable KV caches."""

    def __init__(
        self,
        upstream: Path,
        models: Mapping[str, Path],
        devices: Mapping[str, str],
        seed: int,
        context_frames: int = FRAMES_PER_CHUNK,
    ) -> None:
        upstream = Path(upstream).resolve()
        if not (upstream / "wan" / "modules" / "causal_model.py").is_file():
            raise FileNotFoundError(f"Krea inference source not found at {upstream}")
        if not 0 <= context_frames <= 18:
            raise ValueError("context_frames must be between 0 and 18")
        sys.path.insert(0, str(upstream))
        self.causal = _load_causal_module()
        self.t5 = importlib.import_module("wan.modules.t5")
        self.model_paths = {role: Path(path) for role, path in models.items()}
        self.devices = {role: torch.device(device) for role, device in devices.items()}
        self.aux_device = self.devices["aux"]
        self.context_frames = context_frames
        self.seed = seed
        self.models: dict[str, _Model] = {}
        self.text_encoder = None
        self.tokenizer = None
        self.vae = None
        self.embeddings: dict[str, torch.Tensor] = {}

    def _model(self, role: str) -> _Model:
        if role in self.models:
            return self.models[role]

        if role == "large":
            layout = dict(dim=5120, ffn_dim=13824, num_heads=40, num_layers=40)
        elif role == "small":
            layout = dict(dim=1536, ffn_dim=8960, num_heads=12, num_layers=30)
        else:
            raise ValueError(f"Unknown model role {role!r}")
        path = self.model_paths[role]
        device = self.devices[role]
        print(f"Loading {role} BF16 model on {device} from {path}", flush=True)
        weights = _load_weights(path)
        if "generator_ema" in weights:
            weights = weights["generator_ema"]
        elif "generator" in weights:
            raise ValueError(f"{path} does not include the expected generator_ema weights")
        weights = {key.removeprefix("model."): value for key, value in weights.items()}
        with torch.device("meta"):
            model = self.causal.CausalWanModel(model_type="t2v", **layout)
        model.load_state_dict(weights, strict=True, assign=True)
        model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
        head_dim = layout["dim"] // layout["num_heads"]
        spatial_dim = 2 * (head_dim // 6)
        model.freqs = torch.cat(
            [
                self.causal.rope_params(1024, head_dim - 2 * spatial_dim),
                self.causal.rope_params(1024, spatial_dim),
                self.causal.rope_params(1024, spatial_dim),
            ],
            dim=1,
        ).to(device)
        self.models[role] = _Model(model, device, self.context_frames)
        return self.models[role]

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        if prompt in self.embeddings:
            return self.embeddings[prompt]

        if self.text_encoder is None:
            assets = self.model_paths["wan"]
            stem = assets / "models_t5_umt5-xxl-enc-bf16"
            path = stem.with_suffix(".safetensors")
            if not os.access(path, os.R_OK):
                path = stem.with_suffix(".pth")
            print(f"Loading text encoder on {self.aux_device}", flush=True)
            encoder = self.t5.umt5_xxl(
                encoder_only=True,
                return_tokenizer=False,
                dtype=torch.bfloat16,
                device="meta",
            )
            encoder.load_state_dict(_load_weights(path), strict=True, assign=True)
            self.text_encoder = encoder.eval().requires_grad_(False).to(
                device=self.aux_device, dtype=torch.bfloat16
            )
            self.tokenizer = self.t5.HuggingfaceTokenizer(
                name=str(assets / "google" / "umt5-xxl"),
                seq_len=512,
                clean="whitespace",
                local_files_only=True,
            )
        ids, mask = self.tokenizer([prompt], return_mask=True, add_special_tokens=True)
        length = int(mask.sum())
        context = self.text_encoder(
            ids[:, :length].to(self.aux_device), mask[:, :length].to(self.aux_device)
        )
        self.embeddings[prompt] = context.cpu()
        return self.embeddings[prompt]

    @torch.inference_mode()
    def open(
        self, role: str, index: int, history: Sequence[torch.Tensor], prompt: str
    ) -> _Session:
        model = self._model(role)
        embedding = self.encode_prompt(prompt)
        model.reset()
        session = _Session(model, index, self.seed, embedding)
        if not history or not self.context_frames:
            return session

        pending = self.context_frames - 1
        tail = []
        for chunk in reversed(history):
            if not pending:
                break
            count = min(pending, chunk.shape[1])
            tail.append(chunk[:, -count:].to(model.device))
            pending -= count
        # Keep the first stream latent as a sink and avoid duplicating it before
        # the window fills. All other context comes from the latest committed frames.
        if sum(chunk.shape[1] for chunk in history) <= self.context_frames:
            context = torch.cat([chunk.to(model.device) for chunk in history], dim=1)
        else:
            sink = history[0][:, :1].to(model.device)
            context = torch.cat([sink, *reversed(tail)], dim=1)
        session.replay(context)
        return session

    @torch.inference_mode()
    def decode(self, history: Sequence[torch.Tensor]) -> torch.Tensor:
        """Decode the full commit history as CPU RGB [batch, time, 3, H, W]."""
        if not history:
            raise ValueError("Decoding requires at least one committed chunk")
        if self.vae is None:
            print(f"Loading Wan VAE on {self.aux_device}", flush=True)
            vae_class = importlib.import_module("wan.modules.vae").WanVAE
            self.vae = vae_class(
                vae_pth=str(self.model_paths["wan"] / "Wan2.1_VAE.pth"),
                dtype=torch.bfloat16,
                device=self.aux_device,
            )
        latent = torch.cat(
            [chunk.to(device=self.aux_device, dtype=torch.bfloat16) for chunk in history],
            dim=1,
        )
        with torch.cuda.device(self.aux_device):
            pixels = torch.stack(self.vae.decode(latent.transpose(1, 2))).transpose(1, 2)
        return pixels.mul_(0.5).add_(0.5).clamp_(0, 1).cpu()
