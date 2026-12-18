"""End-to-end WebRTC loopback tests for Dive Backend + OmniContinuousFlow + OmniContextWorker."""

from __future__ import annotations

import asyncio
import fractions
import json
import math
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame

OMNI_DIR = Path(__file__).resolve().parents[1] / "omni"
if not OMNI_DIR.is_dir():
    OMNI_DIR = Path(__file__).resolve().parents[2] / "qwen3-omni-async"
if str(OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(OMNI_DIR))

import omni_adapter as oa
import omni_context_job as ocj
from backend import Backend
from qwen_continuous import ContextClient, OmniContinuousFlow
from test_qwen_text import SyntheticScreen, channel_closed, read


class _FakeTorch:
    long = "int64"

    @staticmethod
    def from_numpy(arr):
        return arr

    @staticmethod
    def tensor(data, dtype=None):
        return list(data)


class _DummyTok:
    eos_token_id = oa.IM_END_ID
    all_special_ids = [oa.IM_END_ID, oa.IM_START_ID]

    @staticmethod
    def encode(text: str, add_special_tokens: bool = False):
        return [1000 + ord(ch) for ch in text]

    @staticmethod
    def decode(ids):
        out = []
        for idx in ids:
            if idx >= 1000:
                out.append(chr(idx - 1000))
        return "".join(out)


class _SyntheticAudio(AudioStreamTrack):
    """48 kHz mono 20ms sine frames encoded over Opus in WebRTC."""

    def __init__(self):
        super().__init__()
        self._pts = 0

    async def recv(self):
        pts = self._pts
        self._pts += 960
        await asyncio.sleep(0.02)
        if pts // 960 < 25:
            samples = [
                int(6000 * math.sin(2 * math.pi * 440 * (pts + i) / 48000))
                for i in range(960)
            ]
            pcm = struct.pack("<960h", *samples)
        else:
            pcm = b"\x00" * 1920
        frame = AudioFrame(format="s16", layout="mono", samples=960)
        frame.sample_rate = 48000
        frame.pts = pts
        frame.time_base = fractions.Fraction(1, 48000)
        frame.planes[0].update(pcm)
        return frame


class _ScriptedOmniAPI:
    def __init__(self, responses):
        self.responses = list(responses)
        self.blocks = []
        self.live = []
        self.audio_calls = []
        self.vision_calls = []
        self.audio_seen = asyncio.Event()
        self.empty = asyncio.Event()
        self._step = 0
        self._tokens = iter(())

    async def create_block(self):
        blk = SimpleNamespace(block_id=len(self.blocks), num_tokens=0)
        self.blocks.append(blk)
        self.live.append(blk)
        self.empty.clear()
        return blk

    async def free_block(self, blk):
        if blk in self.live:
            self.live.remove(blk)
        if not self.live:
            self.empty.set()

    async def prefill_block(
        self,
        input_ids,
        *,
        pixel_values=None,
        image_grid_thw=None,
        mm_token_type_ids=None,
        input_features=None,
        audio_feature_lens=None,
        cache_view=None,
        write_to=None,
        return_logits=False,
    ):
        assert write_to is not None and write_to in self.live
        write_to.num_tokens += len(input_ids)
        if input_features is not None:
            self.audio_calls.append(tuple(input_features.shape))
            self.audio_seen.set()
        if pixel_values is not None:
            self.vision_calls.append(pixel_values)
        return SimpleNamespace(logits=0, block=write_to)

    async def forward(self, input_ids, *, cache_view=None, write_to=None, return_logits=True):
        target = write_to or cache_view[-1]
        assert target in self.live
        target.num_tokens += len(input_ids)
        if not return_logits:
            return SimpleNamespace(logits=0, block=target)
        text = _DummyTok.decode(input_ids)
        if text.endswith('{"act":'):
            idx = min(self._step, len(self.responses) - 1)
            raw = json.dumps(
                {"act": self.responses[idx], "said": "语音指令"},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            self._step += 1
            self._tokens = iter(_DummyTok.encode(raw.removeprefix('{"act":')))
        tok = next(self._tokens, oa.IM_END_ID)
        return SimpleNamespace(logits=tok, block=target)


async def _wait_action(queue: asyncio.Queue):
    async with asyncio.timeout(6):
        while True:
            pkt = await queue.get()
            if pkt.get("type") == "action" and pkt.get("action") != "WAIT":
                return pkt


class OmniDiveE2ETests(unittest.IsolatedAsyncioTestCase):
    def _ensure_torch_stub(self):
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError:
            self.enterContext(patch.dict(sys.modules, {"torch": _FakeTorch}))

    async def test_webrtc_av_loopback_action_and_done(self):
        self._ensure_torch_stub()
        self.enterContext(patch("aioice.ice.get_host_addresses", return_value=["127.0.0.1"]))
        api = _ScriptedOmniAPI([["click", "确定"], ["done"]])

        def mprep(im, _goal, _note):
            return {
                "input_ids": [oa.VISION_START_ID, oa.IMAGE_TOKEN_ID, oa.VISION_END_ID],
                "mm_token_type_ids": [0, 1, 0],
                "pixel_values": im.getpixel((0, 0)),
                "image_grid_thw": [[1, 2, 2]],
            }

        path = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp"))) / "omni.sock"
        server = await ocj.omni_continuous_bind(
            path, api, _DummyTok, mprep, lambda im, _b: im, lambda out: out.logits
        )
        await self.enterAsyncContext(server)

        client = ContextClient(path)
        backend = Backend(None, text_factory=lambda s: OmniContinuousFlow(s, client))
        self.addAsyncCleanup(backend.close)
        await backend.start()

        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(peer.close)
        audio_tx = peer.addTransceiver("audio", direction="sendonly")
        video_tx = peer.addTransceiver("video", direction="sendonly")
        channel = peer.createDataChannel("dive", ordered=True)
        packets = asyncio.Queue()

        def send(kind, **fields):
            channel.send(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

        channel.on("open", lambda: send("start", mode="screen", input="text"))
        channel.on("message", lambda text: packets.put_nowait(json.loads(text)))

        async with asyncio.timeout(10):
            await peer.setLocalDescription(await peer.createOffer())
            sdp = await backend.answer(peer.localDescription.sdp)
            self.assertIn("opus", sdp.lower())
            self.assertIn("vp8/90000", sdp.lower())
            await peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="answer"))
            ready = await read(packets)
            self.assertEqual((ready["type"], ready["input"]), ("ready", "text"))

            audio_track = _SyntheticAudio()
            screen = SyntheticScreen()
            audio_tx.sender.replaceTrack(audio_track)
            video_tx.sender.replaceTrack(screen)

            # Wait until WebRTC delivers >=1 400ms audio chunk into OmniContinuousFlow
            send("instruction", id=1, text="点击确定")
            await api.audio_seen.wait()
            send("tick", rev=1, at=1000)

            pkt = await _wait_action(packets)
            self.assertEqual(pkt["action"], "TAP:确定")
            self.assertEqual(pkt["rev"], 1)
            self.assertGreater(pkt["video"], 0)
            self.assertGreater(pkt["audio"], 0)
            self.assertGreaterEqual(pkt["audio_chunks"], 1)
            self.assertGreaterEqual(pkt["injections"], 1)

            send("ack", seq=pkt["seq"], rev=1, applied=True)
            screen.level = 220
            send("tick", rev=2, at=1200)
            flow = backend.session.text_flow
            while flow.phase != "idle":
                await asyncio.wait_for(flow.changed.wait(), 4)
                await asyncio.sleep(0)

            send("stop")
            await channel_closed(channel)
            await api.empty.wait()

        stats = backend.stats()
        self.assertGreaterEqual(stats["audio"], 400)
        self.assertGreaterEqual(stats["audio_staged"], 1)
        self.assertEqual(stats["actions"], 1)
        self.assertEqual(stats["accepted"], 1)
        self.assertFalse(api.live)

    async def test_obsolete_retry_epoch_bump(self):
        self._ensure_torch_stub()
        api = _ScriptedOmniAPI([["click", "旧建议"], ["click", "重试成功"]])

        def mprep(im, _goal, _note):
            return {
                "input_ids": [oa.VISION_START_ID, oa.IMAGE_TOKEN_ID, oa.VISION_END_ID],
                "mm_token_type_ids": [0, 1, 0],
                "pixel_values": im.getpixel((0, 0)),
                "image_grid_thw": [[1, 2, 2]],
            }

        path = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp"))) / "omni_retry.sock"
        server = await ocj.omni_continuous_bind(
            path, api, _DummyTok, mprep, lambda im, _b: im, lambda out: out.logits
        )
        await self.enterAsyncContext(server)

        client = ContextClient(path)
        backend = Backend(None, text_factory=lambda s: OmniContinuousFlow(s, client))
        self.addAsyncCleanup(backend.close)
        await backend.start()
        session = await backend._new()
        messages = asyncio.Queue()
        session.send = lambda **pkt: messages.put_nowait(pkt)

        def msg(kind, **fields):
            session.message(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

        msg("start", mode="screen", input="text")
        await read(messages)
        msg("tick", rev=1, at=1000)
        msg("instruction", id=1, text="点击目标")

        from PIL import Image

        img1 = Image.new("RGB", (90, 160), (40, 40, 40))
        session.counts["video"] += 1
        session.text_flow.frame(1, session.tick, time.monotonic(), img1, img1)

        first = await _wait_action(messages)
        self.assertEqual(first["action"], "TAP:旧建议")
        self.assertEqual(session.text_flow.epoch, 0)

        msg("ack", seq=first["seq"], rev=1, applied=False, stale=True)
        second = await _wait_action(messages)
        self.assertEqual(second["action"], "TAP:重试成功")
        self.assertEqual(session.text_flow.epoch, 1)
        self.assertEqual(backend.stats()["stale"], 1)

        msg("stop")
        await backend.close()
        await api.empty.wait()

    async def test_static_screen_voice_retrigger(self):
        self._ensure_torch_stub()
        api = _ScriptedOmniAPI([["click", "第一次语音动作"], ["click", "第二次语音动作"]])

        def mprep(im, _goal, _note):
            return {
                "input_ids": [oa.VISION_START_ID, oa.IMAGE_TOKEN_ID, oa.VISION_END_ID],
                "mm_token_type_ids": [0, 1, 0],
                "pixel_values": im.getpixel((0, 0)),
                "image_grid_thw": [[1, 2, 2]],
            }

        path = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp"))) / "omni_static_voice.sock"
        server = await ocj.omni_continuous_bind(
            path, api, _DummyTok, mprep, lambda im, _b: im, lambda out: out.logits
        )
        await self.enterAsyncContext(server)

        client = ContextClient(path)
        backend = Backend(None, text_factory=lambda s: OmniContinuousFlow(s, client))
        self.addAsyncCleanup(backend.close)
        await backend.start()
        session = await backend._new()
        messages = asyncio.Queue()
        session.send = lambda **pkt: messages.put_nowait(pkt)

        def msg(kind, **fields):
            session.message(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

        voiced = struct.pack(
            "<6400h",
            *[int(5000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(6400)],
        )
        silence = b"\x00" * (6400 * 2)

        msg("start", mode="screen", input="text")
        await read(messages)
        msg("tick", rev=1, at=1000)
        msg("instruction", id=1, text="根据语音操作")

        from PIL import Image

        img1 = Image.new("RGB", (90, 160), (40, 40, 40))
        session.text_flow.audio(voiced, 16000)
        session.text_flow.audio(silence, 16000)
        session.counts["video"] += 1
        session.text_flow.frame(1, session.tick, time.monotonic(), img1, img1)

        first = await _wait_action(messages)
        self.assertEqual(first["action"], "TAP:第一次语音动作")
        await asyncio.sleep(0.05)
        self.assertIn("语音指令", session.text_flow.caption)
        msg("ack", seq=first["seq"], rev=1, applied=True, stale=False)

        session.text_flow.audio(voiced, 16000)
        session.text_flow.audio(silence, 16000)
        session.counts["video"] += 1
        session.text_flow.frame(2, session.tick, time.monotonic(), img1, img1)

        second = await _wait_action(messages)
        self.assertEqual(second["action"], "TAP:第二次语音动作")
        await asyncio.sleep(0.05)
        self.assertIn("语音指令", session.text_flow.caption)
        self.assertEqual(len(api.audio_calls), 2)

        msg("stop")
        await backend.close()
        await api.empty.wait()

    async def test_rejected_action_keeps_voice_session_alive(self):
        self._ensure_torch_stub()
        api = _ScriptedOmniAPI([["click", "不存在的按钮"], ["click", "重试按钮"], ["click", "新语音按钮"]])

        def mprep(im, _goal, _note):
            return {
                "input_ids": [oa.VISION_START_ID, oa.IMAGE_TOKEN_ID, oa.VISION_END_ID],
                "mm_token_type_ids": [0, 1, 0],
                "pixel_values": im.getpixel((0, 0)),
                "image_grid_thw": [[1, 2, 2]],
            }

        path = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp"))) / "omni_reject_alive.sock"
        server = await ocj.omni_continuous_bind(
            path, api, _DummyTok, mprep, lambda im, _b: im, lambda out: out.logits
        )
        await self.enterAsyncContext(server)

        client = ContextClient(path)
        backend = Backend(None, text_factory=lambda s: OmniContinuousFlow(s, client))
        self.addAsyncCleanup(backend.close)
        await backend.start()
        session = await backend._new()
        messages = asyncio.Queue()
        session.send = lambda **pkt: messages.put_nowait(pkt)

        def msg(kind, **fields):
            session.message(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

        voiced = struct.pack(
            "<6400h",
            *[int(5000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(6400)],
        )
        silence = b"\x00" * (6400 * 2)

        msg("start", mode="screen", input="text")
        await read(messages)
        msg("tick", rev=1, at=1000)
        msg("instruction", id=1, text="根据用户的实时语音指令操作手机屏幕")

        from PIL import Image

        img1 = Image.new("RGB", (90, 160), (40, 40, 40))
        session.counts["video"] += 1
        session.text_flow.frame(1, session.tick, time.monotonic(), img1, img1)
        await asyncio.sleep(0.1)
        self.assertEqual(len(api.audio_calls), 0)
        self.assertEqual(api._step, 0)

        session.text_flow.audio(voiced, 16000)
        session.text_flow.audio(silence, 16000)
        first = await _wait_action(messages)
        self.assertEqual(first["action"], "TAP:不存在的按钮")

        msg("ack", seq=first["seq"], rev=1, applied=False, stale=False)
        retry_act = await _wait_action(messages)
        self.assertEqual(retry_act["action"], "TAP:重试按钮")
        self.assertTrue(bool(session.text_flow.goal))

        msg("ack", seq=retry_act["seq"], rev=1, applied=False, stale=False)
        await asyncio.sleep(0.1)
        self.assertEqual(session.text_flow.phase, "observing")
        self.assertIn("未找到", session.text_flow.caption)
        self.assertEqual(api._step, 2)

        session.text_flow.audio(voiced, 16000)
        session.text_flow.audio(silence, 16000)
        third = await _wait_action(messages)
        self.assertEqual(third["action"], "TAP:新语音按钮")

        msg("ack", seq=third["seq"], rev=1, applied=True, stale=False)
        msg("tick", rev=2, at=1200)
        img2 = Image.new("RGB", (90, 160), (220, 220, 220))
        session.counts["video"] += 1
        session.text_flow.frame(2, session.tick, time.monotonic(), img2, img2)
        await asyncio.sleep(0.15)
        self.assertEqual(api._step, 3)

        msg("stop")
        await backend.close()
        await api.empty.wait()


if __name__ == "__main__":
    unittest.main()
