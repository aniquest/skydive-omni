"""Text + synthetic RGB/VP8. No external ICE, microphone, phone or model."""
import asyncio
import collections
import json
import time
import unittest
from unittest.mock import patch

from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame
from PIL import Image

from backend import Backend
from qwen_text import TextFlow


class FakeClient:
    """Control each decode independently of the vision lane."""
    def __init__(self):
        self.metrics = collections.Counter()
        self.stages, self.requests = asyncio.Queue(), asyncio.Queue()
        self.stage_gate = asyncio.Event()
        self.stage_gate.set()

    async def stage(self, image):
        self.stages.put_nowait(image)
        await self.stage_gate.wait()
        self.metrics['stage_prefills'] += 1
        return True

    async def decide(self, image, goal, history):
        answer = asyncio.get_running_loop().create_future()
        self.requests.put_nowait((image, goal, history, answer))
        try:
            return await answer
        except asyncio.CancelledError:
            # Even a worker that finishes just as its socket closes cannot
            # leak the old command into another instruction or revision.
            return 'TAP:过期', False


async def read(queue):
    return await asyncio.wait_for(queue.get(), 3)


class TextProtocol(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = FakeClient()
        self.backend = Backend(None, text_factory=lambda s: TextFlow(s, self.client))
        self.addAsyncCleanup(self.backend.close)
        await self.backend.start()
        self.s = await self.backend._new()
        self.messages = asyncio.Queue()
        self.s.send = lambda **packet: self.messages.put_nowait(packet)

    def send(self, kind, **extra):
        self.s.message(json.dumps(dict(type=kind, **extra), ensure_ascii=False))

    async def start(self):
        self.send('start', mode='screen', input='text')
        self.assertEqual(await read(self.messages), dict(type='ready', input='text', step=400))
        self.flow = self.s.text_flow
        self.revision(1)

    def revision(self, n):
        self.send('tick', rev=n, at=1000+n)

    def frame(self, color):
        im = Image.new('RGB', (90, 160), color)
        self.s.counts['video'] += 1
        self.flow.frame(self.s.counts['video'], self.s.tick, time.monotonic(), im, im)
        return im

    async def test_no_implicit_fallback_to_audio_backend(self):
        self.backend.text_factory = None
        self.send('start', mode='screen', input='text')
        self.assertEqual((await read(self.messages))['type'], 'error')
        self.assertFalse(self.s.ready)

    async def test_text_requires_screen_and_valid_instruction(self):
        self.send('start', mode='board', input='text')
        self.assertEqual((await read(self.messages))['type'], 'error')
        self.assertIsNone(self.s.text_flow)

    async def test_validate_text_and_ignore_out_of_order_or_duplicate_ids(self):
        await self.start()
        self.send('instruction', id=2, text='测试' * 250)
        self.send('instruction', id=1, text='')
        self.send('instruction', id=2, text='旧任务')
        self.assertEqual(self.flow.goal, '测试' * 250)
        self.assertEqual(self.s.counts['instructions'], 1)
        for iid, text in [(True, 'x'), (0, 'x'), (2**31, 'x'), (3, 'x\0'), (3, None)]:
            with self.assertRaises(ValueError):
                self.flow.instruction(iid, text)
        self.send('instruction', id=3, text='x' * 501)
        self.assertEqual((await read(self.messages))['type'], 'error')

    async def test_frames_coalesce_while_prefill_and_decode_overlap(self):
        await self.start()
        self.client.stage_gate.clear()
        first = self.frame('red')
        self.assertIs(await read(self.client.stages), first)
        self.send('instruction', id=1, text='选中图标')
        source, _, _, old = await read(self.client.requests)
        self.assertIs(source, first)
        self.frame('blue')
        latest = self.frame('white')
        self.client.stage_gate.set()
        self.assertIs(await read(self.client.stages), latest)
        old.set_result(('TAP:坐标@100,200', False))
        source, _, history, new = await read(self.client.requests)
        self.assertIs(source, latest)
        self.assertEqual(history, [])
        new.set_result(('TAP:坐标@300,400', False))
        msg = await read(self.messages)
        self.assertEqual((msg['action'], msg['frame_id']), ('TAP:坐标@300,400', 3))
        self.assertEqual(self.s.counts['stale'], 1)
        self.assertEqual(self.s.counts['decode_updates'], 2)
        self.assertEqual(self.s.counts['stage_overlap'], 1)

    async def test_new_instruction_supersedes_decode_and_unacknowledged_action(self):
        await self.start()
        self.frame('blue')
        self.send('instruction', id=1, text='第一个任务')
        *_, old = await read(self.client.requests)
        self.send('instruction', id=2, text='')
        self.send('instruction', id=3, text='第二个任务')
        _, goal, history, answer = await read(self.client.requests)
        self.assertTrue(old.cancelled())
        self.assertEqual((goal, history), ('第二个任务', []))
        answer.set_result(('TAP:下一页', True))
        first = await read(self.messages)
        self.assertEqual((first['iid'], first['action']), (3, 'TAP:下一页'))
        self.send('instruction', id=4, text='新任务')
        self.send('ack', seq=first['seq'], rev=1, applied=True)
        _, goal, history, answer = await read(self.client.requests)
        self.assertEqual((goal, history, self.s.counts['acks']), ('新任务', [], 0))
        answer.set_result(('TAP:选项', True))
        second = await read(self.messages)
        self.send('ack', seq=second['seq'], rev=1, applied=False)
        self.assertEqual((self.flow.goal, self.flow.history, self.s.counts['rejected']), ('', [], 1))
        self.assertEqual(self.s.counts['instructions'], 3)

    async def test_ack_must_match_then_require_changed_stable_post_ack_view(self):
        await self.start()
        self.frame('black')
        self.send('instruction', id=1, text='去下一页并点击第三项')
        *_, first = await read(self.client.requests)
        first.set_result(('TAP:下一页', True))
        msg = await read(self.messages)
        self.send('ack', seq=msg['seq'] + 1, rev=1, applied=True)
        self.send('ack', seq=msg['seq'], rev=9, applied=True)
        self.assertIsNotNone(self.flow.pending)
        self.assertEqual(self.s.counts['acks'], 0)
        self.revision(2)
        self.frame('blue')
        self.frame('blue')
        self.send('ack', seq=msg['seq'], rev=1, applied=True)
        self.send('ack', seq=msg['seq'], rev=1, applied=True)
        self.assertEqual(self.s.counts['acks'], 1)
        self.assertIsNone(self.flow._candidate())  # All observations preceded ACK.
        self.frame('black')
        self.frame('black')
        self.assertIsNone(self.flow._candidate())  # Old screen, despite the revision.
        self.frame('white')
        self.assertIsNone(self.flow._candidate())  # Not stable yet.
        self.frame('white')
        _, _, history, answer = await read(self.client.requests)
        self.assertEqual(history, ['TAP:下一页'])
        answer.set_result(('TAP:第三项', False))
        msg = await read(self.messages)
        self.send('ack', seq=msg['seq'], rev=2, applied=True)
        self.assertEqual((self.flow.goal, self.flow.history, self.s.counts['accepted']), ('', [], 2))

    async def test_revision_interrupt_and_stop_clean_up(self):
        await self.start()
        self.frame('red')
        self.send('instruction', id=1, text='做新任务')
        *_, old = await read(self.client.requests)
        self.revision(2)
        new_view = self.frame('green')
        source, _, _, pending = await read(self.client.requests)
        self.assertIs(source, new_view)
        self.assertTrue(old.cancelled())
        self.send('stop')
        await self.backend.close()
        self.assertTrue(pending.cancelled())
        self.assertIsNone(self.flow.current)
        self.assertEqual(self.flow.goal, '')
        self.assertEqual(self.s.counts['actions'], 0)


class SyntheticScreen(VideoStreamTrack):
    level = 36

    async def recv(self):
        pts, clock = await self.next_timestamp()
        frame = VideoFrame(width=96, height=160, format='yuv420p')
        for plane, value in zip(frame.planes, (self.level, 128, 128)):
            plane.update(bytes([value]) * plane.buffer_size)
        frame.pts, frame.time_base = pts, clock
        return frame


class TextRtc(unittest.IsolatedAsyncioTestCase):
    async def test_android_video_only_media(self):
        # Android negotiates two m-lines in standby. Only attach a video
        # source after the text handshake, leaving the audio sender empty.
        self.enterContext(patch('aioice.ice.get_host_addresses', return_value=['127.0.0.1']))
        client = FakeClient()
        backend = Backend(None, text_factory=lambda s: TextFlow(s, client))
        self.addAsyncCleanup(backend.close)
        await backend.start()
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(peer.close)
        audio = peer.addTransceiver('audio', direction='sendonly')
        video = peer.addTransceiver('video', direction='sendonly')
        channel = peer.createDataChannel('dive', ordered=True)
        received = asyncio.Queue()

        def send(kind, **fields):
            channel.send(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

        channel.on('open', lambda: send('start', mode='screen', input='text'))
        channel.on('message', lambda msg: received.put_nowait(json.loads(msg)))

        async def emitted():
            while True:
                msg = await received.get()
                if msg.get('action') != 'WAIT':
                    return msg

        async with asyncio.timeout(8):
            await peer.setLocalDescription(await peer.createOffer())
            answer = await backend.answer(peer.localDescription.sdp)
            self.assertIn('vp8/90000', answer.lower())
            await peer.setRemoteDescription(RTCSessionDescription(sdp=answer, type='answer'))
            self.assertEqual(await read(received), dict(type='ready', input='text', step=400))
            screen = SyntheticScreen()
            video.sender.replaceTrack(screen)
            send('tick', rev=1, at=1000)
            send('instruction', id=1, text='打开示例并选择标签')
            image, goal, history, decision = await read(client.requests)
            self.assertEqual((image.size, goal, history), ((96, 160), '打开示例并选择标签', []))
            self.assertLess(image.getpixel((0, 0))[0], 80)
            decision.set_result(('TAP:打开@示例', True))
            first = await emitted()
            self.assertEqual((first['iid'], first['action'], first['audio'], first['rev']),
                             (1, 'TAP:打开@示例', 0, 1))
            send('ack', seq=first['seq'], rev=1, applied=True)
            send('tick', rev=2, at=1200)
            screen.level = 218
            image, _, history, decision = await read(client.requests)
            self.assertGreater(image.getpixel((0, 0))[0], 160)
            self.assertEqual(history, ['TAP:打开@示例'])
            decision.set_result(('TAP:标签', False))
            second = await emitted()
            self.assertEqual((second['action'], second['rev'], second['streamed']), ('TAP:标签', 2, True))
            self.assertGreater(second['seq'], first['seq'])
            send('ack', seq=second['seq'], rev=2, applied=True)
            send('stop')
            await asyncio.wait_for(channel_closed(channel), 3)
        self.assertIsNone(audio.sender.track)
        stats = backend.stats()
        self.assertEqual((stats['actions'], stats['accepted'], stats['acks']), (2, 2, 2))
        self.assertEqual((stats['audio'], stats['audio_staged'], stats['audio_lost']), (0, 0, 0))
        self.assertGreaterEqual(stats['prepared'], 3)
        self.assertGreaterEqual(stats['staged'], 2)


async def channel_closed(channel):
    if channel.readyState != 'closed':
        event = asyncio.Event()
        channel.on('close', event.set)
        await event.wait()
