"""Standalone AsyncLLM + Qwen3-Omni (Thinker-only) Unix-socket worker for Dive."""

from __future__ import annotations

import argparse
import asyncio
import math
import signal
import sys
from pathlib import Path
from typing import Any, Dict

from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import omni_adapter as oa
from omni_context_job import omni_continuous_bind


def _resize_to_budget(im: Image.Image, visual_tokens: int = 224) -> Image.Image:
    # Qwen3-Omni ViT uses 16x16 patches with 2x2 merge -> 32x32 px per visual token
    unit = 32
    w, h = im.size
    max_area = max(1, visual_tokens) * unit * unit
    scale = math.sqrt(max_area / max(1, w * h))
    nw = max(unit, int(round((w * scale) / unit)) * unit)
    nh = max(unit, int(round((h * scale) / unit)) * unit)
    while (nw // unit) * (nh // unit) > visual_tokens and (nw > unit or nh > unit):
        if nw >= nh and nw > unit:
            nw -= unit
        elif nh > unit:
            nh -= unit
        else:
            break
    return im.resize((nw, nh), Image.Resampling.BILINEAR)


async def serve(model_id: str, socket_path: Path, cuda_graph_max_bs: int, visual_tokens: int) -> None:
    import torch

    merged_py = Path("/content/dive_omni/py")
    if (merged_py / "minisgl").is_dir() and str(merged_py) not in sys.path:
        sys.path.insert(0, str(merged_py))
    from minisgl.llm import AsyncLLM

    llm = AsyncLLM(
        model_id,
        dtype=torch.bfloat16,
        cuda_graph_max_bs=cuda_graph_max_bs,
        shared_cuda_graph_max_depth=32,
        max_seq_len_override=8192,
        max_prefill_rows=8192,
    )
    tok = llm.tokenizer
    proc = llm.processor

    def fit_fn(im: Image.Image, budget: int = visual_tokens) -> Image.Image:
        return _resize_to_budget(im, visual_tokens=budget)

    def mprep_fn(im: Image.Image, _goal: str, _note: str) -> Dict[str, Any]:
        vi = proc.image_processor(images=im, return_tensors="pt")
        grid = vi["image_grid_thw"]
        n_img = int(grid.prod().item() // 4)
        ids = [oa.VISION_START_ID] + [oa.IMAGE_TOKEN_ID] * n_img + [oa.VISION_END_ID]
        mm_types = torch.tensor([0] + [1] * n_img + [0], dtype=torch.long)
        return {
            "input_ids": ids,
            "mm_token_type_ids": mm_types,
            "pixel_values": vi["pixel_values"],
            "image_grid_thw": grid,
        }

    def pick_fn(out) -> int:
        return int(out.logits.argmax().item())

    socket_path.parent.mkdir(parents=True, exist_ok=True)
    server = await omni_continuous_bind(socket_path, llm, tok, mprep_fn, fit_fn, pick_fn)
    print(f"DIVE OMNI socket ready {socket_path}", flush=True)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass

    try:
        async with server:
            await stop.wait()
    finally:
        server.close()
        await server.wait_closed()
        await llm.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--socket", default="/content/dive_omni/dive_context.sock")
    parser.add_argument("--cuda-graph-max-bs", type=int, default=4)
    parser.add_argument("--visual-tokens", type=int, default=224)
    args = parser.parse_args()
    asyncio.run(serve(args.model, Path(args.socket), args.cuda_graph_max_bs, args.visual_tokens))


if __name__ == "__main__":
    main()
