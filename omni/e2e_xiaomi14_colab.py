"""Closed-loop real-device E2E: Xiaomi 14 (ADB) <-> Colab A100 Dive Backend + Qwen3-Omni."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from colab_cli.contents import ContentsClient

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_on_colab as roc

DEFAULT_ADB = os.environ.get("ADB") or shutil.which("adb") or "adb"
DEFAULT_SERIAL = os.environ.get("ANDROID_SERIAL", "")


def _adb(adb: str, serial: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [adb, *(["-s", serial] if serial else []), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"ADB failed ({proc.returncode}): {' '.join(cmd)}\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return proc


def _screencap(adb: str, serial: str, out_png: Path) -> Tuple[int, int]:
    cmd = [adb, *(["-s", serial] if serial else []), "exec-out", "screencap", "-p"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout.startswith(b"\x89PNG"):
        raise RuntimeError(f"screencap failed ({proc.returncode}): {proc.stderr.decode(errors='replace')}")
    out_png.write_bytes(proc.stdout)
    from PIL import Image

    with Image.open(out_png) as im:
        return im.size


def _top_activity(adb: str, serial: str) -> str:
    proc = _adb(adb, serial, "shell", "dumpsys activity activities | grep -E 'topResumedActivity|mResumedActivity' | head -n 2")
    return " | ".join(line.strip() for line in proc.stdout.splitlines() if line.strip())


def _dump_ui_bounds(adb: str, serial: str, label: str) -> Optional[Tuple[int, int, str]]:
    _adb(adb, serial, "shell", "uiautomator dump /sdcard/window_dump.xml >/dev/null && cat /sdcard/window_dump.xml")
    xml_proc = _adb(adb, serial, "shell", "cat /sdcard/window_dump.xml")
    root = ET.fromstring(xml_proc.stdout)
    target = label.strip().lower()
    exact = []
    partial = []
    for node in root.iter("node"):
        txt = (node.attrib.get("text") or "").strip()
        desc = (node.attrib.get("content-desc") or "").strip()
        bounds = node.attrib.get("bounds") or ""
        m = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds)
        if not m:
            continue
        x1, y1, x2, y2 = map(int, m.groups())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        for cand in (txt, desc):
            if not cand:
                continue
            cl = cand.lower()
            if cl == target:
                exact.append((cx, cy, cand))
            elif target in cl or cl in target:
                partial.append((cx, cy, cand))
    chosen = (exact or partial or [None])[0]
    return chosen


def _dispatch_action(adb: str, serial: str, action: str, width: int, height: int) -> Dict[str, Any]:
    if action.startswith("TAP:坐标@"):
        coords = action.split("@", 1)[1].split(",")
        nx, ny = int(coords[0]), int(coords[1])
        px, py = round(nx * width / 1000), round(ny * height / 1000)
        _adb(adb, serial, "shell", f"input tap {px} {py}")
        return {"method": "input_tap_coord", "px": [px, py]}
    if action == "TAP:返回":
        _adb(adb, serial, "shell", "input keyevent 4")
        return {"method": "keyevent_back"}
    if action == "TAP:桌面":
        _adb(adb, serial, "shell", "input keyevent 3")
        return {"method": "keyevent_home"}
    if action == "TAP:回车":
        _adb(adb, serial, "shell", "input keyevent 66")
        return {"method": "keyevent_enter"}
    if action.startswith("TAP:"):
        label = action.split(":", 1)[1]
        if label.startswith("打开@"):
            label = label.split("@", 1)[1]
        hit = _dump_ui_bounds(adb, serial, label)
        if not hit:
            raise RuntimeError(f"Could not locate UI node for action {action!r} in Xiaomi 14 window dump")
        cx, cy, matched = hit
        _adb(adb, serial, "shell", f"input tap {cx} {cy}")
        return {"method": "input_tap_ui_label", "matched_text": matched, "px": [cx, cy]}
    raise RuntimeError(f"Unsupported action for Xiaomi 14 dispatch: {action!r}")


def _colab_webrtc_step(rt, info, local_png: Path, instruction: str, rev: int, iid: int) -> Dict[str, Any]:
    ContentsClient(info).upload(str(local_png), "content/xiaomi_frame.png")
    remote_code = f"""
import json, pathlib, subprocess, sys
code = '''
import asyncio, fractions, json, math, struct, sys
from pathlib import Path
from unittest.mock import patch
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import AudioFrame, VideoFrame
from PIL import Image

ROOT = Path('/content/dive_omni')
for p in (ROOT / 'dive_rtc', ROOT / 'omni'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend import Backend
from qwen_continuous import ContextClient, OmniContinuousFlow

class ScreenTrack(VideoStreamTrack):
    def __init__(self, image):
        super().__init__()
        rgb = image.convert('RGB')
        rgb.thumbnail((540, 960), Image.Resampling.BILINEAR)
        w = max(64, rgb.width - (rgb.width % 2))
        h = max(64, rgb.height - (rgb.height % 2))
        self.img = rgb if (w, h) == rgb.size else rgb.resize((w, h), Image.Resampling.BILINEAR)
        self.pts = 0
    async def recv(self):
        pts = self.pts
        self.pts += 9000
        await asyncio.sleep(0.1)
        f = VideoFrame.from_image(self.img)
        f.pts = pts
        f.time_base = fractions.Fraction(1, 90000)
        return f

class ToneTrack(AudioStreamTrack):
    def __init__(self):
        super().__init__()
        self.pts = 0
    async def recv(self):
        pts = self.pts
        self.pts += 960
        await asyncio.sleep(0.02)
        samples = [int(6000 * math.sin(2 * math.pi * 440 * (pts + i) / 48000)) for i in range(960)]
        f = AudioFrame(format='s16', layout='mono', samples=960)
        f.sample_rate = 48000
        f.pts = pts
        f.time_base = fractions.Fraction(1, 48000)
        f.planes[0].update(struct.pack('<960h', *samples))
        return f

async def run():
    img = Image.open('/content/xiaomi_frame.png').convert('RGB')
    client = ContextClient(ROOT / 'dive_context.sock')
    backend = Backend(None, text_factory=lambda peer: OmniContinuousFlow(peer, client))
    await backend.start()
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    packets = asyncio.Queue()
    def send(kind, **fields):
        channel.send(json.dumps(dict(type=kind, **fields), ensure_ascii=False))
    try:
        with patch('aioice.ice.get_host_addresses', return_value=['127.0.0.1']):
            atx = peer.addTransceiver('audio', direction='sendonly')
            vtx = peer.addTransceiver('video', direction='sendonly')
            channel = peer.createDataChannel('dive', ordered=True)
            channel.on('open', lambda: send('start', mode='screen', input='text'))
            channel.on('message', lambda txt: packets.put_nowait(json.loads(txt)))
            await peer.setLocalDescription(await peer.createOffer())
            sdp = await backend.answer(peer.localDescription.sdp)
            await peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type='answer'))
            async with asyncio.timeout(10):
                while True:
                    p = await packets.get()
                    if p.get('type') == 'ready':
                        break
            atx.sender.replaceTrack(ToneTrack())
            vtx.sender.replaceTrack(ScreenTrack(img))
            send('instruction', id={iid}, text={instruction!r})
            for _ in range(80):
                if backend.stats()['audio_staged'] >= 1:
                    break
                await asyncio.sleep(0.05)
            send('tick', rev={rev}, at={rev * 1000})
            async with asyncio.timeout(30):
                while True:
                    pkt = await packets.get()
                    if pkt.get('type') == 'action' and pkt.get('iid') == {iid} and pkt.get('action') != 'WAIT':
                        break
            send('ack', seq=pkt['seq'], rev={rev}, applied=True)
            send('stop')
            await asyncio.sleep(0.15)
            print('E2E_STEP_JSON:' + json.dumps({{'packet': pkt, 'backend_stats': dict(backend.stats())}}, ensure_ascii=False))
    finally:
        await peer.close()
        await backend.close()

asyncio.run(run())
'''
p = subprocess.run(['/usr/bin/python3', '-c', code], capture_output=True, text=True)
print(p.stdout)
if p.stderr:
    print(p.stderr)
assert p.returncode == 0, f'colab step failed: {{p.returncode}}'
"""
    out = roc.exec_code(rt, remote_code, timeout=90)
    for line in out.splitlines():
        if line.startswith("E2E_STEP_JSON:"):
            return json.loads(line.split("E2E_STEP_JSON:", 1)[1])
    raise RuntimeError(f"Missing E2E_STEP_JSON in Colab output:\n{out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adb", default=DEFAULT_ADB)
    parser.add_argument("--serial", default=DEFAULT_SERIAL)
    parser.add_argument("--out", default=str(HERE / "xiaomi14_omni_e2e_results.json"))
    args = parser.parse_args()

    info, rt = roc.connect_a100()
    try:
        # Ensure persistent omni_worker is running & ready
        assert roc.cmd_worker_status(rt, info), "Colab omni_worker is not READY. Run start-worker first."

        # Pre-step: open Android Settings on Xiaomi 14
        _adb(args.adb, args.serial, "shell", "am start -a android.settings.SETTINGS")
        time.sleep(1.5)
        img_before = HERE / "xiaomi_step1_before.png"
        w, h = _screencap(args.adb, args.serial, img_before)
        act_before = _top_activity(args.adb, args.serial)
        print(f"Xiaomi 14 ({args.serial}, {w}x{h}) before Turn 1: {act_before}", flush=True)

        # Turn 1: Click Bluetooth on Xiaomi 14 Settings
        t1_res = _colab_webrtc_step(
            rt,
            info,
            img_before,
            '点击 "蓝牙"，如果能直接识别按钮文字用 ["click","蓝牙"]，否则用 ["tap",[x,y]]',
            rev=1,
            iid=1,
        )
        pkt1 = t1_res["packet"]
        print("Turn 1 Dive packet:", pkt1, flush=True)
        disp1 = _dispatch_action(args.adb, args.serial, pkt1["action"], w, h)
        time.sleep(1.5)
        img_after1 = HERE / "xiaomi_step1_after.png"
        _screencap(args.adb, args.serial, img_after1)
        act_after1 = _top_activity(args.adb, args.serial)
        print(f"Xiaomi 14 after Turn 1 ({disp1}): {act_after1}", flush=True)

        # Turn 2: Back from Bluetooth subpage
        t2_res = _colab_webrtc_step(
            rt,
            info,
            img_after1,
            '返回上一页，输出 ["back"]',
            rev=2,
            iid=2,
        )
        pkt2 = t2_res["packet"]
        print("Turn 2 Dive packet:", pkt2, flush=True)
        disp2 = _dispatch_action(args.adb, args.serial, pkt2["action"], w, h)
        time.sleep(1.5)
        img_after2 = HERE / "xiaomi_step2_after.png"
        _screencap(args.adb, args.serial, img_after2)
        act_after2 = _top_activity(args.adb, args.serial)
        print(f"Xiaomi 14 after Turn 2 ({disp2}): {act_after2}", flush=True)

        # Cleanup: back to launcher cleanly
        _adb(args.adb, args.serial, "shell", "input keyevent 3")

        results = {
            "device": {"serial": args.serial, "model": "23127PN0CC (Xiaomi 14)", "screen_size": [w, h]},
            "turn1": {
                "activity_before": act_before,
                "packet": pkt1,
                "dispatch": disp1,
                "activity_after": act_after1,
                "backend_stats": t1_res["backend_stats"],
            },
            "turn2": {
                "activity_before": act_after1,
                "packet": pkt2,
                "dispatch": disp2,
                "activity_after": act_after2,
                "backend_stats": t2_res["backend_stats"],
            },
        }
        out_p = Path(args.out)
        out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        print(f"Saved {out_p}", flush=True)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
