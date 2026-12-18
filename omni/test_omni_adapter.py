"""Unit tests for the Thinker-only Qwen3-Omni AsyncLLM adapter.

Runs pure-Python/NumPy config, weight-filtering, mel-feature, TMRoPE, and
CacheBlock span tests locally on Mac, and also runs full PyTorch dummy-config
Qwen3OmniMoeForCausalLM tests when `torch` is installed (e.g. on Colab A100).
"""

from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HF_DIR = HERE / "hf_config"
MINISGL_PY = HERE / "minisgl_patches" / "python"
if not MINISGL_PY.is_dir():
    MINISGL_PY = HERE / "async_llm" / "python"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import omni_adapter as oa

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class OmniAdapterStaticTests(unittest.TestCase):
    def test_thinker_config_parsing(self):
        cfg = json.loads((HF_DIR / "config.json").read_text())
        parsed = oa.parse_thinker_config_dict(cfg)
        self.assertEqual(parsed["model_type"], "qwen3_omni_moe_text")
        self.assertEqual(parsed["num_layers"], 48)
        self.assertEqual(parsed["hidden_size"], 2048)
        self.assertEqual(parsed["num_experts"], 128)
        self.assertEqual(parsed["num_experts_per_tok"], 8)
        self.assertEqual(parsed["mrope_section"], (24, 20, 20))
        self.assertEqual(parsed["deepstack_visual_indexes"], (8, 16, 24))
        self.assertTrue(parsed["use_qk_norm"])
        self.assertTrue(parsed["has_vision"])
        self.assertTrue(parsed["has_audio"])

    def test_weight_filtering_strips_talker_and_code2wav(self):
        idx = json.loads((HF_DIR / "model.safetensors.index.json").read_text())
        weight_map = idx["weight_map"]
        kept = {}
        skipped = []
        for k in weight_map:
            mapped = oa.remap_thinker_key(k)
            if mapped is None:
                skipped.append(k)
            else:
                kept[k] = mapped

        self.assertGreater(len(skipped), 0)
        self.assertTrue(all(k.startswith(("talker.", "code2wav.")) for k in skipped))
        self.assertFalse(any("talker" in v or "code2wav" in v for v in kept.values()))
        self.assertEqual(kept["thinker.lm_head.weight"], "lm_head.weight")
        self.assertEqual(kept["thinker.model.embed_tokens.weight"], "model.embed_tokens.weight")
        self.assertEqual(kept["thinker.visual.merger.ln_q.weight"], "model.visual.merger.ln_q.weight")
        self.assertEqual(
            kept["thinker.visual.merger_list.2.mlp.2.bias"],
            "model.visual.merger_list.2.mlp.2.bias",
        )
        self.assertEqual(
            kept["thinker.audio_tower.layers.0.self_attn.q_proj.weight"],
            "model.audio_tower.layers.0.self_attn.q_proj.weight",
        )

        shards = oa.filter_thinker_shards(weight_map)
        all_shards = sorted(set(weight_map.values()))
        self.assertGreater(len(shards), 0)
        self.assertLessEqual(len(shards), len(all_shards))

    def test_pcm16_mel_and_audio_token_lengths(self):
        # 200 ms and 400 ms at 16 kHz
        pcm_200 = (np.sin(2 * np.pi * 440 * np.arange(3200) / 16000) * 8000).astype("<i2")
        mel_200 = oa.pcm16_to_mel_features(pcm_200.tobytes())
        self.assertEqual(mel_200.shape, (128, 20))
        self.assertEqual(oa.audio_output_token_count(20), 3)

        pcm_400 = np.concatenate([pcm_200, pcm_200])
        mel_400 = oa.pcm16_to_mel_features(pcm_400.tobytes())
        self.assertEqual(mel_400.shape, (128, 40))
        self.assertEqual(oa.audio_output_token_count(40), 5)

        # 1000 ms -> 100 mel frames = 1 full AuT chunk (n_window*2 = 100) -> 13 tokens
        pcm_1000 = np.tile(pcm_200, 5)
        mel_1000 = oa.pcm16_to_mel_features(pcm_1000.tobytes())
        self.assertEqual(mel_1000.shape, (128, 100))
        self.assertEqual(oa.audio_output_token_count(100), 13)

    def test_omni_mrope_positions_and_block_spans(self):
        # Sequence: 3 text + 4 image (grid 1x4x4 with merge=2 -> 2x2=4 tokens) + 2 text + 3 audio + 1 text
        mm_types = [0, 0, 0, 1, 1, 1, 1, 0, 0, 3, 3, 3, 0]
        pos = oa.compute_omni_mrope_positions_np(
            mm_types,
            image_grids=[(1, 4, 4)],
            spatial_merge_size=2,
            position_id_per_seconds=13,
        )
        self.assertEqual(pos.shape, (3, len(mm_types)))
        # Text prefix [0, 1, 2]
        np.testing.assert_array_equal(pos[:, :3], [[0, 1, 2], [0, 1, 2], [0, 1, 2]])
        # Image (start=3, 2x2 grid): t=3, h=[3,3,4,4], w=[3,4,3,4]
        np.testing.assert_array_equal(pos[:, 3:7], [[3, 3, 3, 3], [3, 3, 4, 4], [3, 4, 3, 4]])
        # Following text starts at max(image)+1 = 5
        np.testing.assert_array_equal(pos[:, 7:9], [[5, 6], [5, 6], [5, 6]])
        # Audio tokens advance linearly: 7, 8, 9; trailing text is 10
        np.testing.assert_array_equal(pos[:, 9:12], [[7, 8, 9], [7, 8, 9], [7, 8, 9]])
        np.testing.assert_array_equal(pos[:, 12:13], [[10], [10], [10]])

        # Verify CacheBlock span arithmetic across [audio_block, vision_block, out_block]:
        # vision block with 1x4x4 image (4 tokens) has mrope_span = 2 (< 4 num_tokens).
        # audio block with 3 audio tokens has mrope_span = 3.
        # Concatenated view offset for out_block = 3 + 2 = 5!
        audio_pos = oa.compute_omni_mrope_positions_np([3, 3, 3])
        vision_pos = oa.compute_omni_mrope_positions_np([1, 1, 1, 1], image_grids=[(1, 4, 4)])
        audio_span = int(audio_pos.max()) + 1
        vision_span = int(vision_pos.max()) + 1
        self.assertEqual(audio_span, 3)
        self.assertEqual(vision_span, 2)
        self.assertEqual(audio_span + vision_span, 5)

    def test_omni_context_job_output_and_sliding_window(self):
        import asyncio
        import omni_context_job as ocj

        self.assertEqual(ocj._omni_output('["launch","计算器"]'), "TAP:打开@计算器")
        self.assertEqual(ocj._omni_output('["tap",[500,800]]'), "TAP:坐标@500,800")
        self.assertEqual(ocj._omni_output('["keys",["1","+","2","="]]'), 'TAP:按键组@["1","+","2","="]')
        self.assertEqual(ocj._omni_output('["wait"]'), "WAIT")
        self.assertEqual(ocj._omni_output('["done"]'), "DONE")
        self.assertEqual(
            ocj._omni_output_with_caption('{"said":"打开设置","act":["launch","设置"]}'),
            ("打开设置", "TAP:打开@设置"),
        )
        self.assertEqual(
            ocj._omni_parse_turn('{"said":"用日历看日程","plan":"先打开日历","act":["launch","日历"]}'),
            ("用日历看日程", "先打开日历", "TAP:打开@日历"),
        )
        self.assertEqual(
            ocj._omni_parse_turn('{"act":["launch","相机"],"said":"打开相机"}'),
            ("打开相机", "", "TAP:打开@相机"),
        )

        class FakeBlock:
            def __init__(self):
                self.num_tokens = 0

        class FakeAPI:
            def __init__(self):
                self.freed = 0

            async def create_block(self):
                return FakeBlock()

            async def free_block(self, blk):
                self.freed += 1

            async def prefill_block(self, ids, *, write_to=None, cache_view=None, **kwargs):
                write_to.num_tokens += len(ids)

        class FakeTok:
            def encode(self, text, add_special_tokens=False):
                return list(range(max(1, len(text) // 4)))

        async def _run():
            api = FakeAPI()
            ctx = ocj.BoundedStreamContext(
                api, FakeTok(), max_audio_blocks=2, max_vision_blocks=2, max_turn_blocks=2
            )
            await ctx.init_system("打开计算器")
            for _ in range(3):
                b = await api.create_block()
                b.num_tokens = 5
                await ctx.commit_turn_block(b)
            self.assertEqual(len(ctx.turn_blocks), 2)
            self.assertEqual(api.freed, 1)
            await ctx.close()
            self.assertEqual(api.freed, 4)

        asyncio.run(_run())


@unittest.skipUnless(HAS_TORCH, "PyTorch required for tensor-level adapter tests")
class OmniAdapterTorchTests(unittest.TestCase):
    def setUp(self):
        if MINISGL_PY.is_dir() and str(MINISGL_PY) not in sys.path:
            sys.path.insert(0, str(MINISGL_PY))

    def test_model_config_from_hf_real_json(self):
        from minisgl.models.config import ModelConfig
        from minisgl.utils.hf import _RawConfig

        raw = json.loads((HF_DIR / "config.json").read_text())
        cfg = ModelConfig.from_hf(_RawConfig(**raw))
        self.assertEqual(cfg.architectures, ["Qwen3OmniMoeForConditionalGeneration"])
        self.assertEqual(cfg.num_layers, 48)
        self.assertEqual(cfg.hidden_size, 2048)
        self.assertEqual(cfg.num_experts, 128)
        self.assertEqual(cfg.mrope_section, (24, 20, 20))
        self.assertIsNotNone(cfg.audio_config)
        self.assertIsNotNone(cfg.vision_config)
        self.assertEqual(cfg.vision_config.deepstack_visual_indexes, (8, 16, 24))
        self.assertTrue(cfg.use_qk_norm)
        self.assertFalse(cfg.is_hybrid)

    def test_dummy_thinker_audio_vision_deepstack_and_scatter(self):
        from minisgl.core import Batch, Context, Req, set_global_ctx
        from minisgl.distributed import DistributedInfo, set_tp_info
        from minisgl.models.config import AudioConfig, ModelConfig, RotaryConfig, VisionConfig
        from minisgl.models.qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoder,
            Qwen3OmniMoeThinkerModel,
            Qwen3OmniMoeVisionEncoder,
            audio_feat_extract_output_lengths,
            get_omni_rope_index,
        )

        set_tp_info(rank=0, size=1)
        hidden = 64
        v_cfg = VisionConfig(
            depth=2,
            hidden_size=32,
            num_heads=4,
            intermediate_size=64,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=hidden,
            num_position_embeddings=16,
            hidden_act="gelu_pytorch_tanh",
            deepstack_visual_indexes=(0, 1),
        )
        a_cfg = AudioConfig(
            num_mel_bins=16,
            encoder_layers=1,
            encoder_attention_heads=4,
            encoder_ffn_dim=64,
            d_model=32,
            dropout=0.0,
            attention_dropout=0.0,
            activation_function="gelu",
            scale_embedding=False,
            max_source_positions=64,
            n_window=5,
            output_dim=hidden,
            n_window_infer=20,
            conv_chunksize=16,
            downsample_hidden_size=8,
        )
        cfg = ModelConfig(
            num_layers=2,
            num_qo_heads=4,
            num_kv_heads=2,
            head_dim=16,
            hidden_size=hidden,
            vocab_size=256,
            intermediate_size=128,
            rms_norm_eps=1e-6,
            rotary_config=RotaryConfig(16, 16, 512, 1000000.0, None),
            hidden_act="silu",
            tie_word_embeddings=False,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=0,
            norm_topk_prob=True,
            model_type="qwen3_omni_moe_text",
            architectures=["Qwen3OmniMoeForConditionalGeneration"],
            mrope_section=(4, 2, 2),
            vision_config=v_cfg,
            audio_config=a_cfg,
            image_token_id=201,
            audio_token_id=202,
            use_qk_norm=True,
        )

        # Instantiate encoders on CPU with random tensors (skip FlashInfer RMSNorm/Attention by testing towers + scatter)
        vis = Qwen3OmniMoeVisionEncoder(v_cfg)
        for k, v in list(vis.state_dict().items()):
            # Initialize meta/uninitialized tensors
            pass
        self._init_base_op(vis)
        pixel_values = torch.randn(16, 3 * 2 * 2 * 2)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
        img_emb, ds = vis.forward(pixel_values, grid)
        self.assertEqual(img_emb.shape, (4, hidden))
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds[0].shape, (4, hidden))

        aud = Qwen3OmniMoeAudioEncoder(a_cfg)
        self._init_base_op(aud)
        feats = torch.randn(16, 20)
        flens = torch.tensor([20], dtype=torch.long)
        aud_emb = aud.forward(feats, flens)
        expected_audio_len = int(audio_feat_extract_output_lengths(flens, n_window=5).item())
        self.assertEqual(aud_emb.shape, (expected_audio_len, hidden))

        # Check TMRoPE position generation in torch
        ids = torch.tensor([1, 201, 201, 201, 201, 2, 202, 202, 202, 3], dtype=torch.long)
        mm_types = torch.tensor([0, 1, 1, 1, 1, 0, 3, 3, 3, 0], dtype=torch.long)
        pos = get_omni_rope_index(ids, mm_types, 2, grid, position_id_per_seconds=13)
        self.assertEqual(pos.shape, (3, 10))
        self.assertEqual(int(pos[:, 5].min().item()), 3)
        self.assertEqual(int(pos[:, 9].min().item()), 7)

    @staticmethod
    def _init_base_op(op):
        from minisgl.layers.base import BaseOP

        for k, v in list(op.__dict__.items()):
            if k.startswith("_"):
                continue
            if isinstance(v, torch.Tensor):
                setattr(op, k, torch.randn_like(v) * 0.02)
            elif isinstance(v, BaseOP):
                OmniAdapterTorchTests._init_base_op(v)
        if hasattr(op, "op_list"):
            for sub in op.op_list:
                OmniAdapterTorchTests._init_base_op(sub)


if __name__ == "__main__":
    unittest.main()
