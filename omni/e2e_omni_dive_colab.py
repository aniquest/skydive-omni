"""End-to-end Colab A100 WebRTC + Dive Backend + OmniContinuousFlow + Qwen3-Omni test."""

from __future__ import annotations

import argparse
import asyncio
import fractions
import glob
import io
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

from aiortc import (
    AudioStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from av import AudioFrame, VideoFrame
from PIL import Image

ROOT = Path("/content/dive_omni")
for extra in (ROOT / "dive_rtc", ROOT / "omni"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from backend import Backend  # noqa: E402
from qwen_continuous import ContextClient, OmniContinuousFlow  # noqa: E402


class _LiveScreenTrack(VideoStreamTrack):
    """Streams real PIL screenshots over VP8 RTP."""

    def __init__(self, image: Image.Image):
        super().__init__()
        self._image = self._norm(image)
        self._pts = 0

    @staticmethod
    def _norm(image: Image.Image) -> Image.Image:
        rgb = image.convert("RGB")
        # Keep portrait mobile resolution under 720p with even dimensions for libvpx.
        rgb.thumbnail((540, 960), Image.Resampling.BILINEAR)
        w = max(64, rgb.width - (rgb.width % 2))
        h = max(64, rgb.height - (rgb.height % 2))
        return rgb if (w, h) == rgb.size else rgb.resize((w, h), Image.Resampling.BILINEAR)

    def set_image(self, image: Image.Image) -> None:
        self._image = self._norm(image)

    async def recv(self) -> VideoFrame:
        pts = self._pts
        self._pts += 9000  # 10 fps at 90 kHz clock
        await asyncio.sleep(0.1)
        frame = VideoFrame.from_image(self._image)
        frame.pts = pts
        frame.time_base = fractions.Fraction(1, 90000)
        return frame


class _SineAudioTrack(AudioStreamTrack):
    """Streams 48 kHz mono 20ms PCM frames over Opus RTP."""

    def __init__(self):
        super().__init__()
        self._pts = 0

    async def recv(self) -> AudioFrame:
        pts = self._pts
        self._pts += 960
        await asyncio.sleep(0.02)
        samples = [
            int(6000 * math.sin(2 * math.pi * 440 * (pts + i) / 48000))
            for i in range(960)
        ]
        frame = AudioFrame(format="s16", layout="mono", samples=960)
        frame.sample_rate = 48000
        frame.pts = pts
        frame.time_base = fractions.Fraction(1, 48000)
        frame.planes[0].update(struct.pack("<960h", *samples))
        return frame


def _load_android_samples(limit: int = 2) -> list[dict]:
    snap_dirs = sorted(
        glob.glob("/root/.cache/huggingface/hub/datasets--OS-Copilot--ScreenSpot-v2/snapshots/*")
    )
    assert snap_dirs, "ScreenSpot-v2 snapshot not found in HF cache"
    snap = Path(snap_dirs[-1])
    ann_path = snap / "screenspot_mobile_v2.json"
    zip_path = snap / "screenspotv2_image.zip"
    rows = json.loads(ann_path.read_text())
    android_rows = [r for r in rows if str(r.get("data_source", "")).lower() == "android"]
    selected = (android_rows or rows)[:limit]
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        by_base = {Path(n).name: n for n in zf.namelist()}
        for row in selected:
            name = Path(str(row.get("img_filename") or row.get("file_name"))).name
            im = Image.open(io.BytesIO(zf.read(by_base[name]))).convert("RGB")
            ow, oh = im.size
            bx, by, bw, bh = [float(v) for v in row["bbox"]]
            if max(bx, by, bw, bh) <= 1.0:
                bbox_norm = [bx, by, bx + bw, by + bh]
            else:
                bbox_norm = [bx / ow, by / oh, (bx + bw) / ow, (by + bh) / oh]
            out.append(
                {
                    "instruction": row["instruction"],
                    "image": im,
                    "bbox_norm": [round(v, 4) for v in bbox_norm],
                }
            )
    return out


def _check_hit(action: str, bbox_norm: list[float]) -> bool | None:
    m = re.match(r"^TAP:坐标@(\d+),(\d+)$", action or "")
    if not m:
        return None
    px, py = int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0
    x1, y1, x2, y2 = bbox_norm
    return bool(x1 <= px <= x2 and y1 <= py <= y2)


async def _wait_msg(queue: asyncio.Queue, predicate, timeout: float = 20.0) -> dict:
    async with asyncio.timeout(timeout):
        while True:
            pkt = await queue.get()
            if predicate(pkt):
                return pkt


async def run_e2e(out_path: Path, cuda_graph_max_bs: int) -> dict:
    sock_path = ROOT / "dive_context.sock"
    sock_path.unlink(missing_ok=True)
    worker_log = Path("/content/omni_worker_e2e.log")
    venv_bin = "/content/asyncbench/async_llm/.venv/bin"
    venv_py = f"{venv_bin}/python"
    env = {
        **os.environ,
        "PATH": f"{venv_bin}:{os.environ.get('PATH', '')}",
        "PYTHONPATH": f"{ROOT / 'py'}:{ROOT / 'omni'}",
        "PYTHONUNBUFFERED": "1",
    }

    log_f = open(worker_log, "w")
    t_boot = time.perf_counter()
    worker_proc = subprocess.Popen(
        [
            venv_py,
            "-u",
            str(ROOT / "omni" / "omni_worker.py"),
            "--socket",
            str(sock_path),
            "--cuda-graph-max-bs",
            str(cuda_graph_max_bs),
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )

    try:
        # Wait up to 180s for socket readiness
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            if worker_proc.poll() is not None:
                log_f.flush()
                tail = worker_log.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"omni_worker exited {worker_proc.returncode}:\n{tail}")
            if worker_log.is_file() and "DIVE OMNI socket ready" in worker_log.read_text(errors="replace"):
                if sock_path.exists():
                    break
            await asyncio.sleep(0.5)
        else:
            raise TimeoutError("Timed out waiting for DIVE OMNI socket ready")

        worker_boot_s = round(time.perf_counter() - t_boot, 2)
        print(f"omni_worker ready in {worker_boot_s}s", flush=True)

        samples = _load_android_samples(2)
        client = ContextClient(sock_path)
        backend = Backend(None, text_factory=lambda peer: OmniContinuousFlow(peer, client))
        await backend.start()

        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        packets: asyncio.Queue = asyncio.Queue()

        def send(kind: str, **fields) -> None:
            channel.send(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

        try:
            with patch("aioice.ice.get_host_addresses", return_value=["127.0.0.1"]):
                audio_tx = peer.addTransceiver("audio", direction="sendonly")
                video_tx = peer.addTransceiver("video", direction="sendonly")
                channel = peer.createDataChannel("dive", ordered=True)
                channel.on("open", lambda: send("start", mode="screen", input="text"))
                channel.on("message", lambda text: packets.put_nowait(json.loads(text)))

                await peer.setLocalDescription(await peer.createOffer())
                sdp = await backend.answer(peer.localDescription.sdp)
                assert "opus" in sdp.lower() and "vp8/90000" in sdp.lower()
                await peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="answer"))

                ready = await _wait_msg(packets, lambda p: p.get("type") == "ready", timeout=10.0)
                print("WebRTC DataChannel ready:", ready, flush=True)

                audio_track = _SineAudioTrack()
                screen_track = _LiveScreenTrack(samples[0]["image"])
                audio_tx.sender.replaceTrack(audio_track)
                video_tx.sender.replaceTrack(screen_track)

                turns = []
                # Turn 1 (rev=1, with live Opus->PCM 400ms audio chunk ingestion)
                send(
                    "instruction",
                    id=1,
                    text=f'Click "{samples[0]["instruction"]}" in 0..1000 coords as ["tap",[x,y]].',
                )
                t_aud = time.monotonic() + 4.0
                while time.monotonic() < t_aud and backend.stats()["audio_staged"] < 1:
                    await asyncio.sleep(0.05)
                send("tick", rev=1, at=1000)

                pkt1 = await _wait_msg(
                    packets,
                    lambda p: p.get("type") == "action" and p.get("iid") == 1 and p.get("action") != "WAIT",
                    timeout=30.0,
                )
                send("ack", seq=pkt1["seq"], rev=1, applied=True)
                turns.append(
                    {
                        "turn": 1,
                        "instruction": samples[0]["instruction"],
                        "bbox_norm": samples[0]["bbox_norm"],
                        "bbox_hit": _check_hit(pkt1["action"], samples[0]["bbox_norm"]),
                        "packet": pkt1,
                    }
                )
                print("Turn 1 action:", pkt1, flush=True)

                # Turn 2 (rev=2, switch screenshot on live VP8 track + new instruction)
                screen_track.set_image(samples[1]["image"])
                await asyncio.sleep(0.35)
                send("tick", rev=2, at=2000)
                send(
                    "instruction",
                    id=2,
                    text=f'Click "{samples[1]["instruction"]}" in 0..1000 coords as ["tap",[x,y]].',
                )
                pkt2 = await _wait_msg(
                    packets,
                    lambda p: p.get("type") == "action" and p.get("iid") == 2 and p.get("action") != "WAIT",
                    timeout=30.0,
                )
                send("ack", seq=pkt2["seq"], rev=2, applied=True)
                turns.append(
                    {
                        "turn": 2,
                        "instruction": samples[1]["instruction"],
                        "bbox_norm": samples[1]["bbox_norm"],
                        "bbox_hit": _check_hit(pkt2["action"], samples[1]["bbox_norm"]),
                        "packet": pkt2,
                    }
                )
                print("Turn 2 action:", pkt2, flush=True)

                send("stop")
                await asyncio.sleep(0.2)
                stats = dict(backend.stats())
        finally:
            await peer.close()
            await backend.close()

        result = {
            "worker_boot_seconds": worker_boot_s,
            "cuda_graph_max_bs": cuda_graph_max_bs,
            "webrtc_ice": "127.0.0.1 loopback (VP8 + Opus + DataChannel)",
            "turns": turns,
            "backend_stats": stats,
        }
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return result
    finally:
        if worker_proc.poll() is None:
            worker_proc.send_signal(signal.SIGTERM)
            try:
                worker_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker_proc.kill()
        log_f.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/content/omni_dive_e2e_results.json")
    parser.add_argument("--cuda-graph-max-bs", type=int, default=4)
    args = parser.parse_args()
    asyncio.run(run_e2e(Path(args.out), args.cuda_graph_max_bs))


if __name__ == "__main__":
    main()
