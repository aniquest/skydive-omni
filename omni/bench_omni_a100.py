"""Colab A100 80GB benchmark & verification for AsyncLLM + Qwen3-Omni-30B-A3B-Instruct (Thinker-only)."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import shutil
import statistics
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import omni_adapter as oa


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return round(float(s[idx]), 2)


def _resize_to_budget(im: Image.Image, visual_tokens: int = 224) -> Image.Image:
    # Qwen3-Omni ViT uses 16x16 patches with 2x2 merge -> 32x32 px per visual token
    max_px = visual_tokens * 32 * 32
    w, h = im.size
    if w * h > max_px:
        scale = math.sqrt(max_px / (w * h))
        w = max(32, int(w * scale) // 32 * 32)
        h = max(32, int(h * scale) // 32 * 32)
    else:
        w = max(32, (w + 31) // 32 * 32)
        h = max(32, (h + 31) // 32 * 32)
    return im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)


def _make_synthetic_screen(label: str = "7", size=(448, 896)) -> Image.Image:
    im = Image.new("RGB", size, (245, 247, 250))
    draw = ImageDraw.Draw(im)
    # Draw a calculator-like button labeled `label` at (160, 420, 288, 520)
    draw.rounded_rectangle((160, 420, 288, 520), radius=16, fill=(32, 108, 224))
    draw.text((216, 462), label, fill=(255, 255, 255))
    return im


def _install_minisgl_overlay() -> str:
    import minisgl

    paths = [Path(p).resolve() for p in getattr(minisgl, "__path__", [])]
    if getattr(minisgl, "__file__", None):
        pkg_dir = Path(minisgl.__file__).resolve().parent
    elif paths:
        pkg_dir = paths[0]
    else:
        return "minisgl namespace has no path"

    # If already running from our merged /content/dive_omni/py/minisgl, nothing to overwrite.
    if "dive_omni" in str(pkg_dir):
        return f"using merged {pkg_dir}"

    src_root = HERE.parent / "minisgl"
    if src_root.is_dir():
        for src in src_root.rglob("*.py"):
            rel = src.relative_to(src_root)
            dst = pkg_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        return f"overlayed {src_root} -> {pkg_dir}"
    return f"using existing {pkg_dir}"


async def run_benchmark(
    model_id: str,
    screenspot_n: int,
    visual_tokens: int,
    out_path: Path,
    cuda_graph_max_bs: int = 4,
) -> Dict[str, Any]:
    import torch
    from minisgl.llm import AsyncLLM

    disk = shutil.disk_usage("/content" if Path("/content").exists() else str(HERE))
    print(f"Free disk: {disk.free / (1024**3):.1f} GiB", flush=True)

    t_load = time.perf_counter()
    llm = AsyncLLM(
        model_id,
        dtype=torch.bfloat16,
        cuda_graph_max_bs=cuda_graph_max_bs,
        max_seq_len_override=8192,
        max_prefill_rows=1024,
    )
    load_s = round(time.perf_counter() - t_load, 2)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / (1024**3):.1f} GiB)", flush=True)
    alloc_gib = round(torch.cuda.memory_allocated() / (1024**3), 2)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    torch.cuda.reset_peak_memory_stats()
    print(f"Loaded Thinker-only in {load_s}s | allocated={alloc_gib} GiB | peak={peak_gib} GiB", flush=True)

    tok = llm.tokenizer
    proc = llm.processor

    # 1. Benchmark 200ms and 400ms audio chunk prefill
    audio_ms: Dict[str, List[float]] = {"200ms": [], "400ms": []}
    sys_out = await llm.prefill_block(
        tok.encode("<|im_start|>system\nYou control Android.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False),
        return_logits=False,
    )
    for label, n_samples in (("200ms", 3200), ("400ms", 6400)):
        pcm = (np.sin(2 * np.pi * 440 * np.arange(n_samples) / 16000) * 8000).astype("<i2").tobytes()
        for it in range(12):
            mel = oa.pcm16_to_mel_features(pcm)
            n_mel = int(mel.shape[1])
            n_aud = oa.audio_output_token_count(n_mel)
            ids = [oa.AUDIO_START_ID] + [oa.AUDIO_TOKEN_ID] * n_aud + [oa.AUDIO_END_ID]
            mm_types = torch.tensor([0] + [3] * n_aud + [0], dtype=torch.long)
            t0 = time.perf_counter()
            blk_out = await llm.prefill_block(
                ids,
                cache_view=[sys_out.block],
                input_features=torch.from_numpy(mel),
                audio_feature_lens=torch.tensor([n_mel], dtype=torch.long),
                mm_token_type_ids=mm_types,
                return_logits=False,
            )
            dt = (time.perf_counter() - t0) * 1000
            await llm.free_block(blk_out.block)
            if it >= 2:
                audio_ms[label].append(dt)

    # 2. Benchmark vision frame prefill (224 visual tokens) & action decode
    vision_ms: List[float] = []
    decode_ms: List[float] = []
    decode_toks: List[int] = []

    sample_im = _resize_to_budget(_make_synthetic_screen("7"), visual_tokens=visual_tokens)
    for it in range(12):
        vis_inputs = proc.image_processor(images=sample_im, return_tensors="pt")
        grid = vis_inputs["image_grid_thw"]
        n_img = int(grid.prod().item() // (2 * 2))
        ids = [oa.VISION_START_ID] + [oa.IMAGE_TOKEN_ID] * n_img + [oa.VISION_END_ID]
        mm_types = torch.tensor([0] + [1] * n_img + [0], dtype=torch.long)

        t0 = time.perf_counter()
        v_out = await llm.prefill_block(
            ids,
            cache_view=[sys_out.block],
            pixel_values=vis_inputs["pixel_values"],
            image_grid_thw=grid,
            mm_token_type_ids=mm_types,
            return_logits=False,
        )
        v_dt = (time.perf_counter() - t0) * 1000

        q_ids = tok.encode(
            'Tap button 7.<|im_end|>\n<|im_start|>assistant\n["', add_special_tokens=False
        )
        turn_blk = await llm.create_block()
        t1 = time.perf_counter()
        out = await llm.forward(q_ids, cache_view=[sys_out.block, v_out.block, turn_blk])
        toks = []
        for _ in range(24):
            nxt = int(out.logits.argmax().item())
            if nxt == tok.eos_token_id:
                break
            toks.append(nxt)
            if "]" in tok.decode([nxt]):
                break
            out = await llm.forward([nxt], cache_view=[sys_out.block, v_out.block, turn_blk])
        d_dt = (time.perf_counter() - t1) * 1000

        await llm.free_block(turn_blk)
        await llm.free_block(v_out.block)
        if it >= 2:
            vision_ms.append(v_dt)
            decode_ms.append(d_dt)
            decode_toks.append(len(toks))

    # 3. End-to-end audio + vision probe
    pcm_cmd = (np.sin(2 * np.pi * 440 * np.arange(6400) / 16000) * 6000).astype("<i2").tobytes()
    mel_cmd = oa.pcm16_to_mel_features(pcm_cmd)
    n_mel = int(mel_cmd.shape[1])
    n_aud = oa.audio_output_token_count(n_mel)
    vis_inputs = proc.image_processor(images=sample_im, return_tensors="pt")
    n_img = int(vis_inputs["image_grid_thw"].prod().item() // 4)
    av_ids = (
        [oa.AUDIO_START_ID]
        + [oa.AUDIO_TOKEN_ID] * n_aud
        + [oa.AUDIO_END_ID]
        + [oa.VISION_START_ID]
        + [oa.IMAGE_TOKEN_ID] * n_img
        + [oa.VISION_END_ID]
        + tok.encode('Output JSON action to tap 7.<|im_end|>\n<|im_start|>assistant\n["', add_special_tokens=False)
    )
    av_types = torch.tensor(
        [0] + [3] * n_aud + [0] + [0] + [1] * n_img + [0] + [0] * (len(av_ids) - n_aud - n_img - 4),
        dtype=torch.long,
    )
    av_blk = await llm.create_block()
    av_out = await llm.forward(
        av_ids,
        cache_view=[sys_out.block, av_blk],
        write_to=av_blk,
        pixel_values=vis_inputs["pixel_values"],
        image_grid_thw=vis_inputs["image_grid_thw"],
        input_features=torch.from_numpy(mel_cmd),
        audio_feature_lens=torch.tensor([n_mel], dtype=torch.long),
        mm_token_type_ids=av_types,
    )
    av_toks = []
    cur_logits = av_out.logits
    for _ in range(24):
        nxt = int(cur_logits.argmax().item())
        if nxt == tok.eos_token_id:
            break
        av_toks.append(nxt)
        if "]" in tok.decode([nxt]):
            break
        step_out = await llm.forward([nxt], cache_view=[sys_out.block, av_blk], write_to=av_blk)
        cur_logits = step_out.logits
    av_text = '["' + tok.decode(av_toks)
    await llm.free_block(av_blk)

    # 4. ScreenSpot-v2 Android grounding check
    ss_summary: Dict[str, Any] = {"evaluated": 0}
    if screenspot_n > 0:
        try:
            import re
            from huggingface_hub import hf_hub_download

            ann_path = hf_hub_download(
                repo_id="OS-Copilot/ScreenSpot-v2",
                filename="screenspot_mobile_v2.json",
                repo_type="dataset",
            )
            zip_path = hf_hub_download(
                repo_id="OS-Copilot/ScreenSpot-v2",
                filename="screenspotv2_image.zip",
                repo_type="dataset",
            )
            mobile_rows = json.loads(Path(ann_path).read_text())
            android_rows = [
                r for r in mobile_rows
                if str(r.get("data_source", "")).lower() == "android"
            ]
            has_android = len(android_rows) > 0
            selected_rows = android_rows if has_android else mobile_rows
            subset = selected_rows[:screenspot_n]
            hits = 0
            ss_ms: List[float] = []
            sample_preds: List[Dict[str, Any]] = []
            with zipfile.ZipFile(zip_path) as zf:
                name_by_base = {Path(n).name: n for n in zf.namelist()}
                for row in subset:
                    img_name = row.get("img_filename") or row.get("file_name")
                    zip_member = name_by_base[Path(str(img_name)).name]
                    raw_im = Image.open(io.BytesIO(zf.read(zip_member))).convert("RGB")
                    ow, oh = raw_im.size
                    im = _resize_to_budget(raw_im, visual_tokens=visual_tokens)
                    vi = proc.image_processor(images=im, return_tensors="pt")
                    g = vi["image_grid_thw"]
                    ni = int(g.prod().item() // 4)
                    p_ids = (
                        [oa.VISION_START_ID]
                        + [oa.IMAGE_TOKEN_ID] * ni
                        + [oa.VISION_END_ID]
                        + tok.encode(
                            f'Click "{row["instruction"]}" in 0..1000 coords as ["tap",[x,y]].<|im_end|>\n<|im_start|>assistant\n["tap",[',
                            add_special_tokens=False,
                        )
                    )
                    ptypes = torch.tensor(
                        [0] + [1] * ni + [0] * (len(p_ids) - ni - 1), dtype=torch.long
                    )
                    b = await llm.create_block()
                    t0 = time.perf_counter()
                    o = await llm.forward(
                        p_ids,
                        cache_view=[sys_out.block, b],
                        write_to=b,
                        pixel_values=vi["pixel_values"],
                        image_grid_thw=g,
                        mm_token_type_ids=ptypes,
                    )
                    gen = []
                    logits = o.logits
                    for _ in range(16):
                        nxt = int(logits.argmax().item())
                        gen.append(nxt)
                        if "]" in tok.decode([nxt]):
                            break
                        logits = (await llm.forward([nxt], cache_view=[sys_out.block, b], write_to=b)).logits
                    ss_ms.append((time.perf_counter() - t0) * 1000)
                    await llm.free_block(b)

                    gen_text = tok.decode(gen)
                    m = re.search(r"(\d+)\s*,\s*(\d+)", gen_text)
                    bx, by, bw, bh = [float(v) for v in row["bbox"]]
                    if max(bx, by, bw, bh) <= 1.0:
                        x1, y1, x2, y2 = bx, by, bx + bw, by + bh
                    else:
                        x1, y1, x2, y2 = bx / ow, by / oh, (bx + bw) / ow, (by + bh) / oh
                    pred_xy = None
                    hit = False
                    if m:
                        px, py = int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0
                        pred_xy = [round(px, 4), round(py, 4)]
                        if x1 <= px <= x2 and y1 <= py <= y2:
                            hit = True
                            hits += 1
                    if len(sample_preds) < 5:
                        sample_preds.append(
                            {
                                "instruction": row["instruction"],
                                "pred": pred_xy,
                                "bbox_norm": [round(v, 4) for v in (x1, y1, x2, y2)],
                                "hit": hit,
                            }
                        )

            ss_summary = {
                "evaluated": len(subset),
                "strict_hits": hits,
                "strict_acc": round(hits / max(1, len(subset)), 4),
                "p50_ms": _percentile(ss_ms, 0.5),
                "p95_ms": _percentile(ss_ms, 0.95),
                "total_mobile_rows": len(mobile_rows),
                "android_filtered_rows": len(android_rows),
                "sample_preds": sample_preds,
            }
        except Exception as exc:
            ss_summary = {"evaluated": 0, "error": f"{type(exc).__name__}: {exc}"}

    await llm.free_block(sys_out.block)
    await llm.close()

    results = {
        "model": model_id,
        "cuda_graph_max_bs": cuda_graph_max_bs,
        "load_seconds": load_s,
        "allocated_gib": alloc_gib,
        "peak_vram_gib": peak_gib,
        "audio_200ms_p50_ms": _percentile(audio_ms["200ms"], 0.5),
        "audio_200ms_p95_ms": _percentile(audio_ms["200ms"], 0.95),
        "audio_400ms_p50_ms": _percentile(audio_ms["400ms"], 0.5),
        "audio_400ms_p95_ms": _percentile(audio_ms["400ms"], 0.95),
        "vision_prefill_p50_ms": _percentile(vision_ms, 0.5),
        "vision_prefill_p95_ms": _percentile(vision_ms, 0.95),
        "action_decode_p50_ms": _percentile(decode_ms, 0.5),
        "action_decode_p95_ms": _percentile(decode_ms, 0.95),
        "action_decode_avg_tokens": round(statistics.mean(decode_toks), 2) if decode_toks else 0.0,
        "av_probe_output": av_text,
        "screenspot_android": ss_summary,
    }
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--screenspot-n", type=int, default=50)
    parser.add_argument("--visual-tokens", type=int, default=224)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=4)
    parser.add_argument("--out", default=str(HERE / "omni_a100_results.json"))
    args = parser.parse_args()

    print(_install_minisgl_overlay(), flush=True)
    asyncio.run(
        run_benchmark(
            args.model,
            args.screenspot_n,
            args.visual_tokens,
            Path(args.out),
            cuda_graph_max_bs=args.cuda_graph_max_bs,
        )
    )


if __name__ == "__main__":
    main()
