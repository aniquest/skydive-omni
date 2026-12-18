from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from transformers import PreTrainedConfig


@dataclass(frozen=True)
class RotaryConfig:
    head_dim: int
    rotary_dim: int
    max_position: int
    base: float
    scaling: Dict[str, Any] | None


@dataclass(frozen=True)
class VisionConfig:
    """Qwen3.5 / Qwen3-Omni vision-tower config (ViT). Present only for multimodal."""

    depth: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    in_channels: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    out_hidden_size: int
    num_position_embeddings: int
    hidden_act: str
    deepstack_visual_indexes: tuple[int, ...] = ()


@dataclass(frozen=True)
class AudioConfig:
    """Qwen3-Omni AuT audio encoder config."""

    num_mel_bins: int
    encoder_layers: int
    encoder_attention_heads: int
    encoder_ffn_dim: int
    d_model: int
    dropout: float
    attention_dropout: float
    activation_function: str
    scale_embedding: bool
    max_source_positions: int
    n_window: int
    output_dim: int
    n_window_infer: int
    conv_chunksize: int
    downsample_hidden_size: int


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rotary_config: RotaryConfig
    hidden_act: str
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    model_type: str
    architectures: list[str]
    # Qwen3.5-style hybrid (Gated DeltaNet) extensions; defaults keep other models unchanged.
    partial_rotary_factor: float = 1.0
    attn_output_gate: bool = False
    layer_types: tuple[str, ...] | None = None
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel_dim: int = 0
    # Multimodal (Qwen3.5 vision / Qwen3-Omni audio+vision) extensions
    mrope_section: tuple[int, ...] | None = None
    vision_config: VisionConfig | None = None
    audio_config: AudioConfig | None = None
    image_token_id: int = -1
    video_token_id: int = -1
    audio_token_id: int = -1
    vision_start_token_id: int = -1
    vision_end_token_id: int = -1
    audio_start_token_id: int = -1
    audio_end_token_id: int = -1
    position_id_per_seconds: int = 25
    use_qk_norm: bool = False
    # Serialized square FP8 blocks are indivisible when partitioning MLPs.
    weight_block_size: int = 1

    @property
    def is_multimodal(self) -> bool:
        return self.vision_config is not None

    @property
    def is_moe(self) -> bool:
        return "moe" in self.model_type

    @property
    def is_hybrid(self) -> bool:
        """True only for models with real linear-attention layers (e.g. Qwen3.5).

        Note: recent transformers adds an all-``full_attention`` ``layer_types`` to plain
        Qwen2/Qwen3 configs, so presence of ``layer_types`` alone is not sufficient.
        """
        return self.layer_types is not None and "linear_attention" in self.layer_types

    @property
    def num_kv_layers(self) -> int:
        """Number of layers that own a real KV cache (full-attention layers)."""
        if self.layer_types is None:
            return self.num_layers
        return sum(t == "full_attention" for t in self.layer_types)

    @property
    def num_linear_layers(self) -> int:
        if self.layer_types is None:
            return 0
        return sum(t == "linear_attention" for t in self.layer_types)

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @classmethod
    def from_hf(cls, config: PreTrainedConfig) -> ModelConfig:
        root = config
        top = getattr(config, "thinker_config", None) or config
        if hasattr(top, "text_config") and top.text_config is not None:
            config = top.text_config
            for attr in ("architectures", "rope_parameters"):
                if not getattr(config, attr, None) and getattr(root, attr, None):
                    setattr(config, attr, getattr(root, attr))
                if not getattr(config, attr, None) and getattr(top, attr, None):
                    setattr(config, attr, getattr(top, attr))

        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        tie_word_embeddings = getattr(config, "tie_word_embeddings", False)
        model_type = getattr(config, "model_type", "llama")
        num_experts = getattr(config, "num_local_experts", None) or getattr(
            config, "num_experts", 0
        )
        num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)
        moe_intermediate_size = getattr(config, "moe_intermediate_size", 0)
        shared_expert_intermediate_size = getattr(
            config, "shared_expert_intermediate_size", 0
        )
        # Qwen3.5-MoE intentionally does not expose ``norm_topk_prob`` in its HF
        # config, but its router always renormalizes the selected softmax scores.
        norm_topk_prob = getattr(
            config, "norm_topk_prob", model_type == "qwen3_5_moe_text"
        )
        architectures = getattr(config, "architectures", None) or getattr(
            root, "architectures", ["LlamaForCausalLM"]
        )

        # Rope: Qwen3.5 nests under `rope_parameters`; Qwen3-Omni uses `rope_scaling` + `rope_theta`
        rope_params = getattr(config, "rope_parameters", None)
        partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        mrope_section = None
        if rope_params is not None:
            rope_params = dict(rope_params)
            rope_theta = rope_params.get("rope_theta")
            partial_rotary_factor = rope_params.get("partial_rotary_factor", partial_rotary_factor)
            ms = rope_params.get("mrope_section", None)
            mrope_section = tuple(ms) if ms is not None else None
            rope_params.get("mrope_interleaved", None)
            rope_scaling = (
                rope_params if rope_params.get("rope_type", "default") != "default" else None
            )
        else:
            raw_scaling = getattr(config, "rope_scaling", None)
            if raw_scaling is not None and not isinstance(raw_scaling, dict):
                raw_scaling = raw_scaling.to_dict() if hasattr(raw_scaling, "to_dict") else vars(raw_scaling)
            if isinstance(raw_scaling, dict):
                raw_scaling = dict(raw_scaling)
                ms = raw_scaling.get("mrope_section", None)
                mrope_section = tuple(ms) if ms is not None else None
                rope_scaling = (
                    raw_scaling if raw_scaling.get("rope_type", "default") != "default" else None
                )
            else:
                rope_scaling = None
            rope_theta = getattr(config, "rope_theta", None) or (
                raw_scaling.get("rope_theta") if isinstance(raw_scaling, dict) else None
            )

        # Hybrid linear-attention (Gated DeltaNet) layout, present only on Qwen3.5.
        layer_types = getattr(config, "layer_types", None)
        layer_types = tuple(layer_types) if layer_types is not None else None

        # Vision tower + multimodal token ids (from the top-level / thinker config).
        vc = getattr(top, "vision_config", None)
        vision_config = None
        if vc is not None:
            ds_indexes = tuple(getattr(vc, "deepstack_visual_indexes", ()) or ())
            vision_config = VisionConfig(
                depth=vc.depth,
                hidden_size=vc.hidden_size,
                num_heads=vc.num_heads,
                intermediate_size=vc.intermediate_size,
                in_channels=getattr(vc, "in_channels", 3),
                patch_size=vc.patch_size,
                temporal_patch_size=vc.temporal_patch_size,
                spatial_merge_size=vc.spatial_merge_size,
                out_hidden_size=vc.out_hidden_size,
                num_position_embeddings=getattr(vc, "num_position_embeddings", 2304),
                hidden_act=getattr(vc, "hidden_act", "gelu_pytorch_tanh"),
                deepstack_visual_indexes=ds_indexes,
            )

        ac = getattr(top, "audio_config", None)
        audio_config = None
        if ac is not None:
            audio_config = AudioConfig(
                num_mel_bins=getattr(ac, "num_mel_bins", 128),
                encoder_layers=getattr(ac, "encoder_layers", 32),
                encoder_attention_heads=getattr(ac, "encoder_attention_heads", 20),
                encoder_ffn_dim=getattr(ac, "encoder_ffn_dim", 5120),
                d_model=getattr(ac, "d_model", 1280),
                dropout=float(getattr(ac, "dropout", 0.0)),
                attention_dropout=float(getattr(ac, "attention_dropout", 0.0)),
                activation_function=getattr(ac, "activation_function", "gelu"),
                scale_embedding=bool(getattr(ac, "scale_embedding", False)),
                max_source_positions=getattr(ac, "max_source_positions", 1500),
                n_window=getattr(ac, "n_window", 50),
                output_dim=getattr(ac, "output_dim", config.hidden_size),
                n_window_infer=getattr(ac, "n_window_infer", 800),
                conv_chunksize=getattr(ac, "conv_chunksize", 500),
                downsample_hidden_size=getattr(ac, "downsample_hidden_size", 480),
            )

        return cls(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            # Sparse Qwen3.5-MoE layers have no dense ``intermediate_size``.
            intermediate_size=getattr(config, "intermediate_size", 0),
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            rotary_config=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=config.max_position_embeddings,
                base=rope_theta,
                scaling=rope_scaling,
            ),
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            norm_topk_prob=norm_topk_prob,
            model_type=model_type,
            architectures=architectures,
            partial_rotary_factor=partial_rotary_factor,
            attn_output_gate=getattr(config, "attn_output_gate", False),
            layer_types=layer_types,
            linear_num_key_heads=getattr(config, "linear_num_key_heads", 0),
            linear_num_value_heads=getattr(config, "linear_num_value_heads", 0),
            linear_key_head_dim=getattr(config, "linear_key_head_dim", 0),
            linear_value_head_dim=getattr(config, "linear_value_head_dim", 0),
            linear_conv_kernel_dim=getattr(config, "linear_conv_kernel_dim", 0),
            mrope_section=mrope_section,
            vision_config=vision_config,
            audio_config=audio_config,
            image_token_id=getattr(top, "image_token_id", -1),
            video_token_id=getattr(top, "video_token_id", -1),
            audio_token_id=getattr(top, "audio_token_id", -1),
            vision_start_token_id=getattr(top, "vision_start_token_id", -1),
            vision_end_token_id=getattr(top, "vision_end_token_id", -1),
            audio_start_token_id=getattr(top, "audio_start_token_id", -1),
            audio_end_token_id=getattr(top, "audio_end_token_id", -1),
            position_id_per_seconds=getattr(top, "position_id_per_seconds", 25),
            use_qk_norm=bool(getattr(config, "use_qk_norm", False)),
            weight_block_size=(getattr(root, "quantization_config", None) or {}).get(
                "weight_block_size", [1, 1]
            )[0],
        )
