from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from minisgl.core import get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.utils import div_even

from .base import StateLessOP
from .rotary import get_rope

if TYPE_CHECKING:
    from minisgl.layers import RMSNorm
    from minisgl.models import RotaryConfig


class AttentionLayer(StateLessOP):
    def __init__(
        self,
        layer_id: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_config: RotaryConfig,
        q_norm: RMSNorm | None = None,
        k_norm: RMSNorm | None = None,
        mrope_section: tuple[int, ...] | None = None,
    ):
        assert num_qo_heads % num_kv_heads == 0
        self.layer_id = layer_id
        self.head_dim = head_dim
        tp_size = get_tp_info().size
        self.num_qo_heads = div_even(num_qo_heads, tp_size)
        self.num_kv_heads = div_even(num_kv_heads, tp_size, allow_replicate=True)
        self.qo_attn_dim = self.num_qo_heads * head_dim
        self.kv_attn_dim = self.num_kv_heads * head_dim
        self.rotary = get_rope(
            head_dim=head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rotary_config.base,
            rope_scaling=tuple(rotary_config.scaling.items()) if rotary_config.scaling else None,
        )
        self.q_norm = q_norm
        self.k_norm = k_norm
        self._mrope_section = mrope_section
        self._rope_base = rotary_config.base
        self._mrope_inv_freq = None

    def _apply_mrope(self, x: torch.Tensor, mrope_positions: torch.Tensor) -> torch.Tensor:
        if self._mrope_inv_freq is None:
            self._mrope_inv_freq = 1.0 / (
                self._rope_base
                ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=x.device) / self.head_dim)
            )
        p = mrope_positions.to(x.device).float()  # (3, T)
        freqs3 = p[:, :, None] * self._mrope_inv_freq[None, None, :]  # (3, T, hd/2)
        freqs = freqs3[0].clone()
        for dim, offset in ((1, 1), (2, 2)):
            length = self._mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs[..., idx] = freqs3[dim][..., idx]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(x.dtype)[:, None, :]
        sin = emb.sin().to(x.dtype)[:, None, :]
        x1 = x[..., : self.head_dim // 2]
        x2 = x[..., self.head_dim // 2 :]
        return x * cos + torch.cat((-x2, x1), dim=-1) * sin

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        q, k, v = qkv.split([self.qo_attn_dim, self.kv_attn_dim, self.kv_attn_dim], dim=-1)
        if self.q_norm is not None:
            self.q_norm.forward_inplace(q.view(-1, self.num_qo_heads, self.head_dim))
        if self.k_norm is not None:
            self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))
        # Shared-cache decode (duck-typed to avoid importing shared_cache here):
        # the op rotates K block-relative and rotates per-segment query copies
        # itself, so q/k must be passed through unrotated.
        sc_op = getattr(ctx.batch.attn_metadata, "shared_cache_op", None)
        if sc_op is not None:
            o = sc_op.forward(q, k, v, self.layer_id, ctx.batch)
            return o.view(-1, self.qo_attn_dim)
        mrope_pos = getattr(ctx.batch, "mrope_positions", None)
        if mrope_pos is not None and self._mrope_section is not None:
            q_3d = self._apply_mrope(q.view(-1, self.num_qo_heads, self.head_dim), mrope_pos)
            k_3d = self._apply_mrope(k.view(-1, self.num_kv_heads, self.head_dim), mrope_pos)
            q = q_3d
            k = k_3d.view(-1, self.kv_attn_dim)
        else:
            q, k = self.rotary.forward(ctx.batch.positions, q, k)
            q = q.view(-1, self.num_qo_heads, self.head_dim)
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        return o.view(-1, self.qo_attn_dim)
