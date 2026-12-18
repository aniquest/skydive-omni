"""Thinker-only Qwen3-Omni-MoE model for AsyncLLM (Talker and Code2Wav stripped).

Implements:
- Qwen3OmniMoeAudioEncoder (AuT: 3x Conv2d + 32-layer windowed self-attention)
- Qwen3OmniMoeVisionEncoder (27-layer ViT + main merger + DeepStack mergers at [8, 16, 24])
- Qwen3OmniMoeThinkerModel (48-layer full-attention Qwen3-MoE + interleaved TMRoPE + DeepStack)
- Qwen3OmniMoeForCausalLM (BaseLLMModel registered as Qwen3OmniMoeForConditionalGeneration)
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from minisgl.core import get_global_ctx
from minisgl.layers import (
    BaseOP,
    LinearReplicated,
    OPList,
    ParallelLMHead,
    RMSNormFused,
    VocabParallelEmbedding,
)
from minisgl.utils import nvtx_annotate

from .base import BaseLLMModel
from .qwen3_5_vision import (
    _LayerNorm,
    _PatchEmbed,
    _PosEmbed,
    _VisionBlock,
    vision_bilinear,
    vision_cu_seqlens,
    vision_position_ids,
)
from .utils import MoEMLP, RopeAttn

if TYPE_CHECKING:
    from .config import AudioConfig, ModelConfig, VisionConfig


# ---------------------------------------------------------------------------
# Audio encoder helpers (ported from transformers Qwen3OmniMoeAudioEncoder)
# ---------------------------------------------------------------------------


def _conv3_len(x: torch.Tensor | int) -> torch.Tensor | int:
    x = (x - 1) // 2 + 1
    x = (x - 1) // 2 + 1
    return (x - 1) // 2 + 1


def audio_feat_extract_output_lengths(input_lengths: torch.Tensor, n_window: int = 50):
    """Exact post-CNN sequence length for raw mel frame lengths."""
    chunk_len = n_window * 2
    full_out = _conv3_len(chunk_len)
    rem = input_lengths % chunk_len
    return _conv3_len(rem) + (input_lengths // chunk_len) * full_out


def _chunk_and_pad_features(
    input_features: torch.Tensor, feature_lens: torch.Tensor, n_window: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    chunk_num = torch.ceil(feature_lens / (n_window * 2)).long()
    chunk_lengths = torch.full(
        (int(chunk_num.sum().item()),),
        n_window * 2,
        dtype=torch.long,
        device=feature_lens.device,
    )
    tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
    chunk_lengths[tail_chunk_index] = feature_lens % (n_window * 2)
    chunk_lengths = torch.where(chunk_lengths == 0, n_window * 2, chunk_lengths)

    chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
    padded_feature = nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)
    return padded_feature, chunk_lengths


def _get_valid_indices(chunk_lengths: torch.Tensor, n_window: int) -> torch.Tensor:
    feature_lens_after_cnn = audio_feat_extract_output_lengths(chunk_lengths, n_window)
    max_len_after_cnn = int(feature_lens_after_cnn.max().item())
    mask = (
        torch.arange(max_len_after_cnn, device=chunk_lengths.device)
        < feature_lens_after_cnn.unsqueeze(1)
    )
    return mask.flatten().nonzero().squeeze(-1)


def _get_audio_cu_seqlens(
    chunk_lengths: torch.Tensor,
    feature_lens: torch.Tensor,
    n_window_infer: int,
    n_window: int,
) -> torch.Tensor:
    aftercnn_lens = audio_feat_extract_output_lengths(feature_lens, n_window)
    feature_lens_after_cnn = audio_feat_extract_output_lengths(chunk_lengths, n_window)
    max_len_after_cnn = int(feature_lens_after_cnn.max().item())

    n_window_ratio = n_window_infer // (n_window * 2)
    window_aftercnn = max_len_after_cnn * n_window_ratio

    cu_chunk_lens = [0]
    for cnn_len in aftercnn_lens.tolist():
        cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
        remainder = cnn_len % window_aftercnn
        if remainder != 0:
            cu_chunk_lens += [remainder]

    return torch.tensor(cu_chunk_lens, device=feature_lens.device).cumsum(-1, dtype=torch.int32)


def _build_sinusoids_pos_embed(
    length: int, channels: int, device: torch.device, max_timescale: float = 10000.0
) -> torch.Tensor:
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(
        -log_timescale_increment * torch.arange(channels // 2, dtype=torch.float32, device=device)
    )
    scaled_time = torch.arange(length, dtype=torch.float32, device=device)[:, None] * inv_timescales[None, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


class _Conv2d(BaseOP):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int, padding: int):
        self.weight = torch.empty(out_ch, in_ch, kernel_size, kernel_size)
        self.bias = torch.empty(out_ch)
        self._stride = stride
        self._padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x.to(self.weight.dtype),
            self.weight,
            self.bias,
            stride=self._stride,
            padding=self._padding,
        )


class _AudioAttention(BaseOP):
    def __init__(self, cfg: AudioConfig):
        d = cfg.d_model
        self.q_proj = LinearReplicated(d, d, has_bias=True)
        self.k_proj = LinearReplicated(d, d, has_bias=True)
        self.v_proj = LinearReplicated(d, d, has_bias=True)
        self.out_proj = LinearReplicated(d, d, has_bias=True)
        self._num_heads = cfg.encoder_attention_heads
        self._head_dim = d // cfg.encoder_attention_heads

    def forward(self, x: torch.Tensor, seg_lens: List[int]) -> torch.Tensor:
        n = x.shape[0]
        h, d = self._num_heads, self._head_dim
        q = self.q_proj.forward(x).view(n, h, d)
        k = self.k_proj.forward(x).view(n, h, d)
        v = self.v_proj.forward(x).view(n, h, d)
        outs: List[torch.Tensor] = []
        off = 0
        for length in seg_lens:
            sl = slice(off, off + length)
            qs = q[sl].transpose(0, 1).unsqueeze(0)
            ks = k[sl].transpose(0, 1).unsqueeze(0)
            vs = v[sl].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(qs, ks, vs)
            outs.append(o.squeeze(0).transpose(0, 1))
            off += length
        return self.out_proj.forward(torch.cat(outs, dim=0).reshape(n, -1))


class _AudioEncoderLayer(BaseOP):
    def __init__(self, cfg: AudioConfig):
        d = cfg.d_model
        self.self_attn_layer_norm = _LayerNorm(d, eps=1e-5)
        self.self_attn = _AudioAttention(cfg)
        self.final_layer_norm = _LayerNorm(d, eps=1e-5)
        self.fc1 = LinearReplicated(d, cfg.encoder_ffn_dim, has_bias=True)
        self.fc2 = LinearReplicated(cfg.encoder_ffn_dim, d, has_bias=True)
        self._act = F.gelu if cfg.activation_function == "gelu" else F.silu

    def forward(self, x: torch.Tensor, seg_lens: List[int]) -> torch.Tensor:
        x = x + self.self_attn.forward(self.self_attn_layer_norm.forward(x), seg_lens)
        h = self.fc2.forward(self._act(self.fc1.forward(self.final_layer_norm.forward(x))))
        return x + h


class Qwen3OmniMoeAudioEncoder(BaseOP):
    def __init__(self, cfg: AudioConfig):
        self._cfg = cfg
        ds = cfg.downsample_hidden_size
        self.conv2d1 = _Conv2d(1, ds, 3, 2, 1)
        self.conv2d2 = _Conv2d(ds, ds, 3, 2, 1)
        self.conv2d3 = _Conv2d(ds, ds, 3, 2, 1)
        freq_out = (((cfg.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2
        self.conv_out = LinearReplicated(ds * freq_out, cfg.d_model, has_bias=False)
        self.layers = OPList([_AudioEncoderLayer(cfg) for _ in range(cfg.encoder_layers)])
        self.ln_post = _LayerNorm(cfg.d_model, eps=1e-5)
        self.proj1 = LinearReplicated(cfg.d_model, cfg.d_model, has_bias=True)
        self.proj2 = LinearReplicated(cfg.d_model, cfg.output_dim, has_bias=True)
        self._act = F.gelu if cfg.activation_function == "gelu" else F.silu
        self._pos_emb: torch.Tensor | None = None

    @nvtx_annotate("AudioTower")
    def forward(
        self, input_features: torch.Tensor, feature_lens: torch.Tensor
    ) -> torch.Tensor:
        cfg = self._cfg
        dev = self.conv2d1.weight.device
        input_features = input_features.to(dev)
        feature_lens = feature_lens.to(dev)
        if input_features.dim() == 3:
            # Flatten (batch, mel_bins, frames) using feature_lens -> (mel_bins, total_frames)
            parts = [input_features[i, :, : int(feature_lens[i].item())] for i in range(input_features.shape[0])]
            input_features = torch.cat(parts, dim=1)

        padded_feature, chunk_lengths = _chunk_and_pad_features(
            input_features, feature_lens, cfg.n_window
        )
        valid_indices = _get_valid_indices(chunk_lengths, cfg.n_window)
        cu_seqlens = _get_audio_cu_seqlens(
            chunk_lengths, feature_lens, cfg.n_window_infer, cfg.n_window
        )
        seg_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()

        padded_feature = padded_feature.unsqueeze(1).to(dtype=self.conv2d1.weight.dtype)
        padded_embeds = []
        for chunk in padded_feature.split(cfg.conv_chunksize, dim=0):
            h = F.gelu(self.conv2d1.forward(chunk))
            h = F.gelu(self.conv2d2.forward(h))
            h = F.gelu(self.conv2d3.forward(h))
            padded_embeds.append(h)
        padded_embed = torch.cat(padded_embeds, dim=0)

        b, c, f, t = padded_embed.size()
        padded_embed = self.conv_out.forward(
            padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        )

        if self._pos_emb is None or self._pos_emb.device != dev:
            self._pos_emb = _build_sinusoids_pos_embed(
                cfg.max_source_positions, cfg.d_model, dev
            )
        pos = self._pos_emb[: padded_embed.shape[1], :].unsqueeze(0).to(padded_embed.dtype)
        padded_embed = padded_embed + pos
        x = torch.index_select(
            padded_embed.reshape(-1, padded_embed.shape[-1]), 0, valid_indices
        )

        for layer in self.layers.op_list:
            x = layer.forward(x, seg_lens)

        x = self.ln_post.forward(x)
        x = self._act(self.proj1.forward(x))
        return self.proj2.forward(x)


# ---------------------------------------------------------------------------
# Vision encoder with DeepStack mergers
# ---------------------------------------------------------------------------


class _OmniMLPSequential(BaseOP):
    """Matches HF `mlp.0`, `mlp.2` weight paths under `merger` / `merger_list.*`."""

    def __init__(self, in_dim: int, out_dim: int):
        # Note: index 0 and 2 match nn.ModuleList([Linear, GELU, Linear]).
        setattr(self, "0", LinearReplicated(in_dim, in_dim, has_bias=True))
        setattr(self, "2", LinearReplicated(in_dim, out_dim, has_bias=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(getattr(self, "0").forward(x))
        return getattr(self, "2").forward(x)


class _OmniPatchMerger(BaseOP):
    def __init__(self, cfg: VisionConfig, *, use_postshuffle_norm: bool = False):
        merged = cfg.hidden_size * (cfg.spatial_merge_size**2)
        self._merged = merged
        self._use_postshuffle_norm = use_postshuffle_norm
        self.ln_q = _LayerNorm(merged if use_postshuffle_norm else cfg.hidden_size, eps=1e-6)
        self.mlp = _OmniMLPSequential(merged, cfg.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_postshuffle_norm:
            x = self.ln_q.forward(x.view(-1, self._merged))
        else:
            x = self.ln_q.forward(x).view(-1, self._merged)
        return self.mlp.forward(x)


class Qwen3OmniMoeVisionEncoder(BaseOP):
    has_deepstack = True

    def __init__(self, cfg: VisionConfig):
        self.patch_embed = _PatchEmbed(cfg)
        self.pos_embed = _PosEmbed(cfg.num_position_embeddings, cfg.hidden_size)
        self.blocks = OPList([_VisionBlock(cfg) for _ in range(cfg.depth)])
        self.merger = _OmniPatchMerger(cfg, use_postshuffle_norm=False)
        self._deepstack_indexes = list(cfg.deepstack_visual_indexes)
        self.merger_list = OPList(
            [_OmniPatchMerger(cfg, use_postshuffle_norm=True) for _ in self._deepstack_indexes]
        )
        self._merge = cfg.spatial_merge_size
        self._side = int(cfg.num_position_embeddings**0.5)
        self._head_dim = cfg.hidden_size // cfg.num_heads
        self._rope_dim = self._head_dim // 2
        self._inv_freq: torch.Tensor | None = None

    @nvtx_annotate("VisionTower")
    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        dev = pixel_values.device
        grid_thw = grid_thw.to(dev)
        bi, bw = vision_bilinear(grid_thw, self._side, self._merge)
        pos_ids = vision_position_ids(grid_thw, self._merge)
        cu = vision_cu_seqlens(grid_thw)
        seg_lens = (cu[1:] - cu[:-1]).tolist()

        x = self.patch_embed.forward(pixel_values)
        pos_embeds = (self.pos_embed.weight[bi] * bw[:, :, None]).sum(0)
        x = x + pos_embeds.to(x.dtype)

        if self._inv_freq is None:
            d = self._rope_dim
            self._inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32, device=dev) / d)
            )
        rot = (pos_ids[..., None].float() * self._inv_freq).flatten(1)
        emb = torch.cat((rot, rot), dim=-1)
        cos = emb.cos()
        sin = emb.sin()

        deepstack_features: List[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks.op_list):
            x = blk.forward(x, cos, sin, seg_lens)
            if idx in self._deepstack_indexes:
                merger_idx = self._deepstack_indexes.index(idx)
                deepstack_features.append(self.merger_list.op_list[merger_idx].forward(x))

        return self.merger.forward(x), deepstack_features


# ---------------------------------------------------------------------------
# TMRoPE position index computation (text=0, image=1, video=2, audio=3)
# ---------------------------------------------------------------------------


def _omni_vision_pos_3d(
    start: int,
    t: int,
    h: int,
    w: int,
    merge: int,
    position_id_per_seconds: int,
    device,
) -> torch.Tensor:
    lt, lh, lw = t, h // merge, w // merge
    pt = torch.arange(lt, device=device) * position_id_per_seconds
    ph = torch.arange(lh, device=device)
    pw = torch.arange(lw, device=device)
    pt_grid = pt.view(-1, 1, 1).expand(lt, lh, lw).flatten() + start
    ph_grid = ph.view(1, -1, 1).expand(lt, lh, lw).flatten() + start
    pw_grid = pw.view(1, 1, -1).expand(lt, lh, lw).flatten() + start
    return torch.stack([pt_grid, ph_grid, pw_grid], dim=0)


def get_omni_rope_index(
    input_ids: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    spatial_merge_size: int,
    image_grid_thw: Optional[torch.Tensor] = None,
    position_id_per_seconds: int = 13,
) -> torch.Tensor:
    """Compute [3, T] TMRoPE positions for a flat 1D token sequence.

    Token types: 0 = text, 1 = image, 2 = video, 3 = audio.
    Audio and text both advance linearly along all 3 axes.
    """
    device = input_ids.device
    types = mm_token_type_ids.tolist()
    grids = iter(image_grid_thw.tolist()) if image_grid_thw is not None else iter(())

    parts: List[torch.Tensor] = []
    cur = 0
    for key, group in itertools.groupby(enumerate(types), lambda x: x[1]):
        g = list(group)
        n = g[-1][0] + 1 - g[0][0]
        if key in (0, 3):  # text or audio -> 1D sequential along all 3 axes
            parts.append(torch.arange(n, device=device).view(1, -1).expand(3, -1) + cur)
            cur += n
        elif key in (1, 2):  # image or video
            t, h, w = (int(v) for v in next(grids))
            pos = _omni_vision_pos_3d(
                cur, t, h, w, spatial_merge_size, position_id_per_seconds, device
            )
            parts.append(pos)
            cur = int(pos.max().item()) + 1
        else:
            raise ValueError(f"Unexpected mm_token_type_ids entry == {key}")
    return torch.cat(parts, dim=1).reshape(3, -1)


# ---------------------------------------------------------------------------
# Thinker LLM backbone + LM head
# ---------------------------------------------------------------------------


class Qwen3OmniMoeDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        self.self_attn = RopeAttn(config, layer_id, has_qk_norm=config.use_qk_norm)
        self.mlp = MoEMLP(config)
        self.input_layernorm = RMSNormFused(size=config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(size=config.hidden_size, eps=config.rms_norm_eps)
        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


class Qwen3OmniMoeThinkerModel(BaseOP):
    def __init__(self, config: ModelConfig):
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        self.visual = (
            Qwen3OmniMoeVisionEncoder(config.vision_config)
            if config.vision_config is not None
            else None
        )
        self.audio_tower = (
            Qwen3OmniMoeAudioEncoder(config.audio_config)
            if config.audio_config is not None
            else None
        )
        self.layers = OPList(
            [Qwen3OmniMoeDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNormFused(size=config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        input_features: Optional[torch.Tensor] = None,
        audio_feature_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        batch = get_global_ctx().batch

        audio_embeds = getattr(batch, "audio_embeds", None)
        if audio_embeds is None and input_features is not None:
            assert self.audio_tower is not None, "audio_tower not initialized"
            audio_embeds = self.audio_tower.forward(input_features, audio_feature_lens)
        if audio_embeds is not None:
            assert mm_token_type_ids is not None
            audio_mask = mm_token_type_ids == 3
            x = x.clone()
            x[audio_mask] = audio_embeds.to(x.dtype)

        image_embeds = getattr(batch, "image_embeds", None)
        deepstack_embeds = getattr(batch, "deepstack_visual_embeds", None)
        if image_embeds is None and pixel_values is not None:
            assert self.visual is not None, "visual tower not initialized"
            image_embeds, deepstack_embeds = self.visual.forward(pixel_values, image_grid_thw)

        visual_pos_mask: Optional[torch.Tensor] = None
        if image_embeds is not None:
            assert mm_token_type_ids is not None
            image_mask = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
            if getattr(batch, "image_embeds_token_aligned", False):
                x = torch.where(image_mask[:, None], image_embeds.to(x.dtype), x)
            else:
                x = x.clone()
                x[image_mask] = image_embeds.to(x.dtype)
            visual_pos_mask = image_mask
            if batch.mrope_positions is None and pixel_values is not None:
                assert batch.size == 1, "batching multimodal prefills requires precomputed mrope_positions"
                mrope_pos = get_omni_rope_index(
                    input_ids,
                    mm_token_type_ids,
                    self.config.vision_config.spatial_merge_size,
                    image_grid_thw,
                    self.config.position_id_per_seconds,
                )
                batch.mrope_positions = mrope_pos.to(x.device)
                batch.mrope_span_override = int(mrope_pos.max().item()) + 1

        residual: torch.Tensor | None = None
        for layer_idx, layer in enumerate(self.layers.op_list):
            x, residual = layer.forward(x, residual)
            if deepstack_embeds is not None and layer_idx < len(deepstack_embeds) and visual_pos_mask is not None:
                if visual_pos_mask.any():
                    x = x.clone()
                    x[visual_pos_mask] = x[visual_pos_mask] + deepstack_embeds[layer_idx].to(x.dtype)

        return self.norm.forward(x, residual)[0]


class Qwen3OmniMoeForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = Qwen3OmniMoeThinkerModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        output = self.model.forward(
            batch.input_ids,
            pixel_values=batch.pixel_values,
            image_grid_thw=batch.image_grid_thw,
            mm_token_type_ids=batch.mm_token_type_ids,
            input_features=getattr(batch, "input_features", None),
            audio_feature_lens=getattr(batch, "audio_feature_lens", None),
        )
        return self.lm_head.forward(output)


__all__ = [
    "Qwen3OmniMoeAudioEncoder",
    "Qwen3OmniMoeVisionEncoder",
    "Qwen3OmniMoeThinkerModel",
    "Qwen3OmniMoeForCausalLM",
    "audio_feat_extract_output_lengths",
    "get_omni_rope_index",
]
