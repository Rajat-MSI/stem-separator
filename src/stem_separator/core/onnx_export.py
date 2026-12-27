"""Export pretrained HTDemucs models to FP32 ONNX for universal GPU inference.

Exports only the real-valued neural core (excluding complex STFT/iSTFT) so the
resulting `.onnx` graph runs cleanly on DirectML (NVIDIA / AMD / Intel GPUs on
Windows) and CPU with virtually zero audio quality loss.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np


def _build_core_module(model: object, training_length: int) -> object:
    """Wrap an HTDemucs instance exposing only real-valued (mix, mag) -> (x, xt)."""
    import torch
    from einops import rearrange
    from torch import nn

    class _HTDemucsCore(nn.Module):
        def __init__(self, inner: object, train_len: int) -> None:
            super().__init__()
            self.train_len = train_len
            self.num_sources = len(inner.sources)  # type: ignore[attr-defined]
            self.encoder = inner.encoder  # type: ignore[attr-defined]
            self.decoder = inner.decoder  # type: ignore[attr-defined]
            self.tencoder = inner.tencoder  # type: ignore[attr-defined]
            self.tdecoder = inner.tdecoder  # type: ignore[attr-defined]
            self.freq_emb = inner.freq_emb  # type: ignore[attr-defined]
            self.freq_emb_scale = float(getattr(inner, "freq_emb_scale", 0.0))
            self.depth = int(inner.depth)  # type: ignore[attr-defined]
            self.bottom_channels = int(inner.bottom_channels)  # type: ignore[attr-defined]
            if self.bottom_channels:
                self.channel_upsampler = inner.channel_upsampler  # type: ignore[attr-defined]
                self.channel_downsampler = inner.channel_downsampler  # type: ignore[attr-defined]
                self.channel_upsampler_t = inner.channel_upsampler_t  # type: ignore[attr-defined]
                self.channel_downsampler_t = inner.channel_downsampler_t  # type: ignore[attr-defined]
            self.crosstransformer = inner.crosstransformer  # type: ignore[attr-defined]

            if self.freq_emb is not None:
                n_freqs = int(self.freq_emb.embedding.num_embeddings)
                self.register_buffer(
                    "_freq_idx", torch.arange(n_freqs, dtype=torch.long), persistent=False
                )

        def forward(self, mix: torch.Tensor, mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            B, _C, Fq, T = mag.shape

            mean = mag.mean(dim=(1, 2, 3), keepdim=True)
            std = mag.std(dim=(1, 2, 3), keepdim=True)
            x = (mag - mean) / (1e-5 + std)

            xt = mix
            meant = xt.mean(dim=(1, 2), keepdim=True)
            stdt = xt.std(dim=(1, 2), keepdim=True)
            xt = (xt - meant) / (1e-5 + stdt)

            saved: list[torch.Tensor] = []
            saved_t: list[torch.Tensor] = []
            lengths: list[int] = []
            lengths_t: list[int] = []

            for idx, encode in enumerate(self.encoder):
                lengths.append(int(x.shape[-1]))
                inject = None
                if idx < len(self.tencoder):
                    lengths_t.append(int(xt.shape[-1]))
                    tenc = self.tencoder[idx]
                    xt = tenc(xt)
                    if not tenc.empty:
                        saved_t.append(xt)
                    else:
                        inject = xt
                x = encode(x, inject)
                if idx == 0 and self.freq_emb is not None:
                    emb = self.freq_emb(self._freq_idx).t()[None, :, :, None].expand_as(x)
                    x = x + self.freq_emb_scale * emb
                saved.append(x)

            if self.crosstransformer is not None:
                if self.bottom_channels:
                    _b, _c, f, _t = x.shape
                    x = rearrange(x, "b c f t-> b c (f t)")
                    x = self.channel_upsampler(x)
                    x = rearrange(x, "b c (f t)-> b c f t", f=f)
                    xt = self.channel_upsampler_t(xt)

                x, xt = self.crosstransformer(x, xt)

                if self.bottom_channels:
                    x = rearrange(x, "b c f t-> b c (f t)")
                    x = self.channel_downsampler(x)
                    x = rearrange(x, "b c (f t)-> b c f t", f=f)
                    xt = self.channel_downsampler_t(xt)

            for idx, decode in enumerate(self.decoder):
                skip = saved.pop(-1)
                x, pre = decode(x, skip, lengths.pop(-1))
                offset = self.depth - len(self.tdecoder)
                if idx >= offset:
                    tdec = self.tdecoder[idx - offset]
                    length_t = lengths_t.pop(-1)
                    if tdec.empty:
                        pre = pre[:, :, 0]
                        xt, _ = tdec(pre, None, length_t)
                    else:
                        skip_t = saved_t.pop(-1)
                        xt, _ = tdec(xt, skip_t, length_t)

            x = x.view(B, self.num_sources, -1, Fq, T)
            x = x * std[:, None] + mean[:, None]

            xt = xt.view(B, self.num_sources, -1, self.train_len)
            xt = xt * stdt[:, None] + meant[:, None]
            return x, xt

    return _HTDemucsCore(model, training_length)


def _rewrite_splits_for_directml(onnx_path: Path) -> int:
    """Replace 2-way `Split` nodes with two `Slice` nodes for DirectML accuracy.

    `onnxruntime-directml` 1.24.x has a numerical corruption bug on HTDemucs
    `Split` nodes (affecting GLU activations). Replacing them with explicit
    `Slice` pairs preserves exact FP32 parity (>72 dB SNR) and runs faster.
    """
    import onnx  # type: ignore[import-untyped]
    from onnx import helper, numpy_helper, shape_inference  # type: ignore[import-untyped]

    model = onnx.load(str(onnx_path))
    inferred = shape_inference.infer_shapes(model)
    shapes = {
        vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim]
        for vi in (
            list(inferred.graph.value_info)
            + list(inferred.graph.input)
            + list(inferred.graph.output)
        )
    }

    new_nodes = []
    replaced = 0
    for node in model.graph.node:
        if node.op_type == "Split" and len(node.output) == 2 and node.input[0] in shapes:
            shp = shapes[node.input[0]]
            axis = 0
            for attr in node.attribute:
                if attr.name == "axis":
                    axis = int(helper.get_attribute_value(attr))
            if axis < 0:
                axis += len(shp)
            dim = shp[axis] if 0 <= axis < len(shp) else 0
            if dim > 0 and dim % 2 == 0:
                half = dim // 2
                prefix = node.name or f"split_{replaced}"
                s0 = f"{prefix}_s0"
                e0 = f"{prefix}_e0"
                e1 = f"{prefix}_e1"
                ax = f"{prefix}_ax"
                new_nodes.extend(
                    [
                        helper.make_node(
                            "Constant", [], [s0], value=numpy_helper.from_array(np.array([0], dtype=np.int64))
                        ),
                        helper.make_node(
                            "Constant", [], [e0], value=numpy_helper.from_array(np.array([half], dtype=np.int64))
                        ),
                        helper.make_node(
                            "Constant", [], [e1], value=numpy_helper.from_array(np.array([dim], dtype=np.int64))
                        ),
                        helper.make_node(
                            "Constant", [], [ax], value=numpy_helper.from_array(np.array([axis], dtype=np.int64))
                        ),
                        helper.make_node("Slice", [node.input[0], s0, e0, ax], [node.output[0]]),
                        helper.make_node("Slice", [node.input[0], e0, e1, ax], [node.output[1]]),
                    ]
                )
                replaced += 1
                continue
        new_nodes.append(node)

    if replaced > 0:
        del model.graph.node[:]
        model.graph.node.extend(new_nodes)
        onnx.save(model, str(onnx_path))
    return replaced


def export_htdemucs_to_onnx(
    model_name: str,
    output_dir: Path,
    segment_override: Optional[float] = None,
    opset_version: int = 17,
) -> tuple[Path, Path]:
    """Export a pretrained HTDemucs model (e.g. 'htdemucs' or 'htdemucs_6s') to FP32 ONNX.

    Returns `(onnx_path, metadata_json_path)`.
    """
    import torch
    from demucs.htdemucs import HTDemucs  # type: ignore[import-untyped]
    from demucs.pretrained import get_model  # type: ignore[import-untyped]

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    bag = get_model(model_name)
    if len(bag.models) != 1:
        raise ValueError(
            f"Expected single-model bag for '{model_name}', got {len(bag.models)} sub-models."
        )
    inner = bag.models[0]
    if not isinstance(inner, HTDemucs):
        raise TypeError(f"Expected HTDemucs model for '{model_name}', got {type(inner).__name__}.")
    if not inner.cac:
        raise ValueError(f"Only CaC (complex-as-channels) HTDemucs models are supported: {model_name}.")

    inner.cpu()
    inner.eval()

    segment = float(segment_override if segment_override is not None else inner.segment)
    samplerate = int(inner.samplerate)
    audio_channels = int(inner.audio_channels)
    nfft = int(inner.nfft)
    hop_length = int(inner.hop_length)
    training_length = int(segment * samplerate)
    le = int(math.ceil(training_length / hop_length))
    freqs = nfft // 2

    core = _build_core_module(inner, training_length)
    core.eval()  # type: ignore[attr-defined]

    dummy_mix = torch.zeros((1, audio_channels, training_length), dtype=torch.float32)
    dummy_mag = torch.zeros((1, audio_channels * 2, freqs, le), dtype=torch.float32)

    onnx_path = output_dir / f"{model_name}.onnx"
    meta_path = output_dir / f"{model_name}.json"

    # Disable PyTorch fused MHA fastpath so MultiheadAttention exports as standard ONNX ops
    prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(
                core,
                (dummy_mix, dummy_mag),
                str(onnx_path),
                input_names=["mix", "mag"],
                output_names=["x", "xt"],
                opset_version=opset_version,
                do_constant_folding=True,
                export_params=True,
                dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)

    _rewrite_splits_for_directml(onnx_path)

    metadata = {
        "model_name": model_name,
        "sources": list(inner.sources),
        "samplerate": samplerate,
        "audio_channels": audio_channels,
        "segment": segment,
        "nfft": nfft,
        "hop_length": hop_length,
        "training_length": training_length,
        "freqs": freqs,
        "spec_frames": le,
        "cac": True,
        "opset_version": opset_version,
        "dtype": "float32",
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return onnx_path, meta_path


def compute_snr_db(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Compute Signal-to-Noise Ratio (dB) between reference and candidate waveforms."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    noise = ref - cand
    signal_power = float(np.sum(ref * ref))
    noise_power = float(np.sum(noise * noise))
    if noise_power <= 1e-20:
        return 120.0
    if signal_power <= 1e-20:
        return 0.0
    return 10.0 * math.log10(signal_power / noise_power)
