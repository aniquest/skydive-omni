"""Thinker-only adapter helpers for AsyncLLM + Qwen3-Omni-30B-A3B-Instruct.

Provides pure-Python / NumPy utilities (usable both locally and on GPU):
- Thinker-only safetensors key filtering/remapping and shard selection
- Thinker config extraction from Qwen3OmniMoe config.json
- Whisper-compatible 128-bin log-mel feature extraction for 16 kHz PCM chunks
- Audio token length and TMRoPE position helpers
- Bundling helper to sync patched minisgl files onto Colab A100
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SKIP_PREFIXES = ("talker.", "code2wav.", "vision_tower.", "multi_modal_projector.")

# Special token IDs from Qwen/Qwen3-Omni-30B-A3B-Instruct
IM_START_ID = 151644
IM_END_ID = 151645
VISION_START_ID = 151652
VISION_END_ID = 151653
IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656
AUDIO_START_ID = 151669
AUDIO_END_ID = 151670
AUDIO_TOKEN_ID = 151675


def remap_thinker_key(raw_name: str, *, include_vision: bool = True, include_audio: bool = True) -> Optional[str]:
    """Map a Qwen3-Omni safetensors weight key to AsyncLLM's Thinker-only namespace.

    Returns ``None`` if the weight belongs to Talker/Code2Wav or a disabled tower.
    """
    if raw_name.startswith(SKIP_PREFIXES):
        return None
    name = raw_name
    if name.startswith("thinker."):
        name = name.removeprefix("thinker.")
        if name.startswith("visual."):
            if not include_vision:
                return None
            return "model." + name
        if name.startswith("audio_tower."):
            if not include_audio:
                return None
            return "model." + name
    return name


def filter_thinker_shards(weight_map: Dict[str, str]) -> List[str]:
    """Return sorted safetensors shard filenames needed for Thinker-only loading."""
    return sorted(
        {
            shard
            for key, shard in weight_map.items()
            if not key.startswith(SKIP_PREFIXES)
        }
    )


def parse_thinker_config_dict(raw_cfg: dict) -> dict:
    """Extract normalized Thinker text/vision/audio/mRoPE metadata from config.json."""
    thinker = raw_cfg.get("thinker_config", raw_cfg)
    text = thinker.get("text_config", thinker)
    rope_scaling = text.get("rope_scaling") or text.get("rope_parameters") or {}
    vision = thinker.get("vision_config")
    audio = thinker.get("audio_config")
    return {
        "architectures": raw_cfg.get("architectures", ["Qwen3OmniMoeForConditionalGeneration"]),
        "model_type": text.get("model_type", "qwen3_omni_moe_text"),
        "num_layers": text["num_hidden_layers"],
        "hidden_size": text["hidden_size"],
        "num_attention_heads": text["num_attention_heads"],
        "num_key_value_heads": text["num_key_value_heads"],
        "head_dim": text.get("head_dim", text["hidden_size"] // text["num_attention_heads"]),
        "num_experts": text.get("num_experts", 0),
        "num_experts_per_tok": text.get("num_experts_per_tok", 0),
        "moe_intermediate_size": text.get("moe_intermediate_size", 0),
        "shared_expert_intermediate_size": text.get("shared_expert_intermediate_size", 0),
        "norm_topk_prob": bool(text.get("norm_topk_prob", True)),
        "use_qk_norm": bool(text.get("use_qk_norm", False)),
        "tie_word_embeddings": bool(text.get("tie_word_embeddings", False)),
        "vocab_size": text["vocab_size"],
        "mrope_section": tuple(rope_scaling.get("mrope_section", ())) or None,
        "rope_theta": text.get("rope_theta", rope_scaling.get("rope_theta", 1000000)),
        "position_id_per_seconds": thinker.get("position_id_per_seconds", 13),
        "image_token_id": thinker.get("image_token_id", IMAGE_TOKEN_ID),
        "video_token_id": thinker.get("video_token_id", VIDEO_TOKEN_ID),
        "audio_token_id": thinker.get("audio_token_id", AUDIO_TOKEN_ID),
        "vision_start_token_id": thinker.get("vision_start_token_id", VISION_START_ID),
        "vision_end_token_id": thinker.get("vision_end_token_id", VISION_END_ID),
        "audio_start_token_id": thinker.get("audio_start_token_id", AUDIO_START_ID),
        "audio_end_token_id": thinker.get("audio_end_token_id", AUDIO_END_ID),
        "deepstack_visual_indexes": tuple(vision.get("deepstack_visual_indexes", ())) if vision else (),
        "has_vision": vision is not None,
        "has_audio": audio is not None,
    }


def audio_output_token_count(num_mel_frames: int, n_window: int = 50) -> int:
    """Exact post-AuT token length matching `_get_feat_extract_output_lengths`."""
    if num_mel_frames <= 0:
        return 0
    def _conv3(x: int) -> int:
        x = (x - 1) // 2 + 1
        x = (x - 1) // 2 + 1
        return (x - 1) // 2 + 1

    chunk_len = n_window * 2
    full_chunks = num_mel_frames // chunk_len
    rem = num_mel_frames % chunk_len
    rem_tokens = _conv3(rem) if rem > 0 else 0
    return full_chunks * _conv3(chunk_len) + rem_tokens


def _slaney_mel_filterbank(sr: int = 16000, n_fft: int = 400, n_mels: int = 128) -> np.ndarray:
    """Whisper / HuggingFace WhisperFeatureExtractor Slaney mel filterbank [n_mels, n_fft//2 + 1]."""
    def hz_to_mel(hz):
        f_min = 0.0
        f_sp = 200.0 / 3.0
        mels = (hz - f_min) / f_sp
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        if np.ndim(hz) == 0:
            if hz >= min_log_hz:
                return min_log_mel + math.log(hz / min_log_hz) / logstep
            return mels
        out = np.array(mels, dtype=np.float64)
        mask = hz >= min_log_hz
        out[mask] = min_log_mel + np.log(hz[mask] / min_log_hz) / logstep
        return out

    def mel_to_hz(mels):
        f_min = 0.0
        f_sp = 200.0 / 3.0
        freqs = f_min + f_sp * mels
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        mask = mels >= min_log_mel
        freqs[mask] = min_log_hz * np.exp(logstep * (mels[mask] - min_log_mel))
        return freqs

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    min_mel = hz_to_mel(0.0)
    max_mel = hz_to_mel(sr / 2.0)
    mel_pts = np.linspace(min_mel, max_mel, n_mels + 2)
    filter_freqs = mel_to_hz(mel_pts)

    fdiff = np.diff(filter_freqs)
    ramps = filter_freqs[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


_MEL_FILTERS: Optional[np.ndarray] = None


def pcm16_to_mel_features(
    pcm_s16le: bytes | np.ndarray,
    *,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 128,
) -> np.ndarray:
    """Convert 16 kHz mono s16le PCM to Whisper-style log-mel features [n_mels, frames]."""
    global _MEL_FILTERS
    if isinstance(pcm_s16le, (bytes, bytearray, memoryview)):
        wav = np.frombuffer(pcm_s16le, dtype="<i2").astype(np.float32) / 32768.0
    else:
        wav = np.asarray(pcm_s16le, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return np.zeros((n_mels, 0), dtype=np.float32)

    if _MEL_FILTERS is None or _MEL_FILTERS.shape[0] != n_mels:
        _MEL_FILTERS = _slaney_mel_filterbank(sample_rate, n_fft, n_mels)

    pad = n_fft // 2
    if wav.size < n_fft:
        wav = np.pad(wav, (0, n_fft - wav.size))
    padded = np.pad(wav, (pad, pad), mode="reflect")
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    n_frames = 1 + (padded.size - n_fft) // hop_length
    # Drop final frame to match WhisperFeatureExtractor (stft[..., :-1])
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, n_fft), strides=strides
    )[:-1]
    if frames.shape[0] == 0:
        return np.zeros((n_mels, 0), dtype=np.float32)
    stft = np.fft.rfft(np.ascontiguousarray(frames) * window[None, :], n=n_fft, axis=-1)
    magnitudes = (np.abs(stft) ** 2).T  # [n_freqs, T]
    # Avoid spurious BLAS FPE flags on small arrays by summing weighted bins directly.
    mel_spec = np.einsum("mf,ft->mt", _MEL_FILTERS, magnitudes, optimize=False)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)


def compute_omni_mrope_positions_np(
    mm_token_type_ids: Sequence[int],
    image_grids: Sequence[Tuple[int, int, int]] = (),
    spatial_merge_size: int = 2,
    position_id_per_seconds: int = 13,
) -> np.ndarray:
    """Reference NumPy TMRoPE [3, T] position calculation (0=text, 1=img, 2=vid, 3=audio)."""
    types = list(mm_token_type_ids)
    grids = iter(image_grids)
    parts: List[np.ndarray] = []
    cur = 0
    i = 0
    while i < len(types):
        k = types[i]
        j = i + 1
        while j < len(types) and types[j] == k:
            j += 1
        n = j - i
        if k in (0, 3):
            seq = np.arange(n, dtype=np.int64) + cur
            parts.append(np.broadcast_to(seq[None, :], (3, n)).copy())
            cur += n
        elif k in (1, 2):
            t, h, w = next(grids)
            lt, lh, lw = t, h // spatial_merge_size, w // spatial_merge_size
            assert n == lt * lh * lw, f"expected {lt*lh*lw} tokens for grid {(t,h,w)}, got {n}"
            pt = np.repeat(np.arange(lt, dtype=np.int64) * position_id_per_seconds, lh * lw) + cur
            ph = np.tile(np.repeat(np.arange(lh, dtype=np.int64), lw), lt) + cur
            pw = np.tile(np.arange(lw, dtype=np.int64), lt * lh) + cur
            pos = np.stack([pt, ph, pw], axis=0)
            parts.append(pos)
            cur = int(pos.max()) + 1
        else:
            raise ValueError(f"Unexpected mm_token_type_ids entry: {k}")
        i = j
    return np.concatenate(parts, axis=1) if parts else np.zeros((3, 0), dtype=np.int64)


def build_patched_minisgl_bundle(
    async_llm_root: str | Path,
    extra_files: Sequence[str | Path | Tuple[str | Path, str]] = (),
) -> bytes:
    """Create a zip of patched minisgl files + extra scripts for Colab upload."""
    root = Path(async_llm_root) / "python" / "minisgl"
    rel_files = [
        "core.py",
        "layers/attention.py",
        "models/config.py",
        "models/weight.py",
        "models/utils.py",
        "models/register.py",
        "models/qwen3_omni_moe.py",
        "shared_cache/session.py",
        "scheduler/async_engine.py",
        "llm/async_llm.py",
        "utils/hf.py",
    ]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rel_files:
            zf.write(root / rel, f"minisgl/{rel}")
        for extra in extra_files:
            if isinstance(extra, tuple):
                src, arc = Path(extra[0]), extra[1]
            else:
                src = Path(extra)
                arc = f"omni/{src.name}"
            zf.write(src, arc)
    return buf.getvalue()
