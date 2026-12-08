"""Single-node LatentDuet with independently replayed predictors."""

import math
import zlib

import torch
import torch.nn.functional as functional

from .sampling import generate


def _dct_matrix(dtype):
    positions = torch.arange(4, dtype=dtype)
    frequency = positions[:, None]
    matrix = torch.cos(math.pi * frequency * (positions + 0.5) / 4) / math.sqrt(2)
    matrix[0, :] = 0.5
    return matrix


def _pack(tensor):
    return zlib.compress(tensor.detach().contiguous().numpy().tobytes())


def _unpack(payload, shape, dtype):
    return torch.frombuffer(bytearray(zlib.decompress(payload)), dtype=dtype).reshape(shape)


def encode_residual(residual, quantization):
    if quantization == 0:
        if not torch.isfinite(residual).all():
            raise ValueError("Cannot encode a non-finite correction residual")
        return _pack(residual.to(device="cpu", dtype=torch.float64))

    residual = residual.to(device="cpu", dtype=torch.float32)
    height, width = residual.shape[-2:]
    padded = functional.pad(residual, (0, -width % 4, 0, -height % 4))
    blocks = padded.unfold(-2, 4, 4).unfold(-2, 4, 4)
    dct = _dct_matrix(residual.dtype)
    coefficients = ((dct @ blocks @ dct.T) / quantization).round()
    if not torch.isfinite(coefficients).all() or coefficients.abs().max() >= 2**31:
        raise ValueError("Correction residual exceeds the range of finite 32-bit coefficients")
    return _pack(coefficients.to(torch.int32))


def decode_residual(payload, shape, quantization):
    if quantization == 0:
        return _unpack(payload, shape, torch.float64)

    height, width = shape[-2:]
    tile_rows, tile_cols = (height + 3) // 4, (width + 3) // 4
    tiles = (*shape[:-2], tile_rows, tile_cols, 4, 4)
    coefficients = _unpack(payload, tiles, torch.int32).float() * quantization
    dct = _dct_matrix(coefficients.dtype)
    blocks = dct.T @ coefficients @ dct
    padded = blocks.transpose(-3, -2).reshape(*shape[:-2], 4 * tile_rows, 4 * tile_cols)
    return padded[..., :height, :width]


class LatentDuet:
    """Commit the reconstruction when correction arrives; otherwise commit the edge output."""

    def __init__(self, quantization=0.0, drop_chunks=()):
        if not math.isfinite(quantization) or quantization < 0:
            raise ValueError("quantization must be finite and nonnegative")
        self.quantization = quantization
        self.drop_chunks = frozenset(drop_chunks)

    def generate_chunk(self, backend, index, history, prompt):
        edge, _ = generate(backend.open("small", index, history, prompt))
        replica, _ = generate(backend.open("small", index, history, prompt))
        cloud, _ = generate(backend.open("large", index, history, prompt))

        # Both predictors replay the same committed prefix and noise from independent sessions.
        dtype = torch.float64 if self.quantization == 0 else torch.float32
        edge_cpu = edge.to(device="cpu", dtype=dtype)
        replica_cpu = replica.to(device="cpu", dtype=dtype)
        cloud_cpu = cloud.to(device="cpu", dtype=dtype)
        payload = encode_residual(cloud_cpu - replica_cpu, self.quantization)
        dropped = index in self.drop_chunks
        log = {
            "route": "fallback" if dropped else "corrected",
            "large_steps": 4,
            "small_steps": 8,
            "transmitted_bytes": len(payload),
            "received_bytes": 0 if dropped else len(payload),
            "quantization": self.quantization,
            "predictor_max_abs_diff": (edge_cpu - replica_cpu).abs().max().item(),
        }

        if dropped:
            return edge, log
        correction = decode_residual(payload, edge.shape, self.quantization)
        reconstruction = (edge_cpu + correction).to(device=edge.device, dtype=cloud.dtype)
        log["cloud_mae"] = (reconstruction.to(device="cpu", dtype=dtype) - cloud_cpu).abs().mean().item()
        return reconstruction, log
