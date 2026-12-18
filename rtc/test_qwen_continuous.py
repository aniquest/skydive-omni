"""Exercise the live text session over synthetic frames and loopback WebRTC.

Protocol tests script the IPC stream. The WebRTC loopback uses the actual
worker and IPC, with a scripted token API in place of a model.
"""
import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from PIL import Image

from backend import Backend
from qwen_continuous import ContextClient, ContinuousFlow
from test_qwen_context_job import ScriptedAPI, make_env
from test_qwen_text import SyntheticScreen, channel_closed, read


class Worker:
    """One bidirectional stream per goal. Keep both directions independent."""

    def __init__(self, iid, goal):
        self.iid, self.goal = iid, goal
        self.inputs, self.outputs = asyncio.Queue(), asyncio.Queue()
        self.closed = asyncio.Event()
        self.reading = asyncio.Event()

    async def send(self, message, image=None):
        self.inputs.put_nowait((message, image))

    async def recv(self):
        self.reading.set()
        message = await self.outputs.get()
        if isinstance(message, Exception):
            raise message
        return message

    async def close(self):
        self.closed.set()

    async def event(self, op):
        message, image = await read(self.inputs)
        if message['op'] != op:
            raise AssertionError(f"expected {op}, got {message}")
        return message, image

    def propose(self, frame, action, *, more=False, **counters):
        info = dict(ctx=71, injections=1, prev_seq=0, pre_ack_frames=0,
                    pre_ack_tokens=0, during_decode=0, context_rollovers=0)
        info.update(counters)
        self.reading.clear()
        self.outputs.put_nowait(dict(op='candidate', frame_id=frame['frame_id'],
                                     action=action, more=more, ms=19, **info))


class Client:
    def __init__(self):
        self.streams = asyncio.Queue()
        self.opened = 0

    async def open(self, iid, goal):
        stream = Worker(iid, goal)
        self.streams.put_nowait(stream)
        self.opened += 1
        return stream


async def action(queue):
    async with asyncio.timeout(3):
        while True:
            packet = await queue.get()
            if packet.get('action') != 'WAIT':
                return packet


class ContinuousProtocol(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = Client()
        self.backend = Backend(None, text_factory=lambda s: ContinuousFlow(s, self.client))
        self.addAsyncCleanup(self.backend.close)
        await self.backend.start()
        self.s = await self.backend._new()
        self.messages = asyncio.Queue()
        self.s.send = lambda **packet: self.messages.put_nowait(packet)
        self.send('start', mode='screen', input='text')
        ready = await read(self.messages)
        self.assertEqual((ready['type'], ready['input']), ('ready', 'text'))
        self.send('tick', rev=1, at=1000)
        self.frame('red')
        self.send('instruction', id=1, text='先翻页再选择标签')
        self.worker = await read(self.client.streams)
        self.first, _ = await self.worker.event('frame')
        self.assertEqual((self.worker.iid, self.worker.goal), (1, '先翻页再选择标签'))

    def send(self, kind, **fields):
        self.s.message(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

    def frame(self, color):
        image = Image.new('RGB', (90, 160), color)
        self.s.counts['video'] += 1
        self.s.text_flow.frame(self.s.counts['video'], self.s.tick, time.monotonic(), image, image)

    async def first_action(self):
        self.worker.propose(self.first, 'TAP:下一页', more=True)
        packet = await action(self.messages)
        sent, _ = await self.worker.event('sent')
        self.assertEqual((packet['iid'], packet['rev'], packet['action']), (1, 1, 'TAP:下一页'))
        self.assertEqual((sent['seq'], sent['frame_id']), (packet['seq'], self.first['frame_id']))
        return packet['seq']

    async def pending_second(self):
        seq = await self.first_action()
        self.send('tick', rev=2, at=1100)
        self.frame('blue')
        self.frame('blue')
        view, _ = await self.worker.event('frame')
        self.assertEqual(view['rev'], 2)
        self.buffered_view = view
        self.worker.propose(view, 'TAP:标签', prev_seq=seq, injections=2,
                            pre_ack_frames=1, pre_ack_tokens=5)
        # The worker can keep publishing results while the first ACK is absent.
        await asyncio.wait_for(self.worker.reading.wait(), 2)
        self.assertEqual((self.s.counts['actions'], self.s.counts['acks']), (1, 0))
        return seq

    async def test_pre_ack_candidate_is_released_only_by_the_matching_ack(self):
        seq = await self.pending_second()
        self.send('ack', seq=seq+9, rev=1, applied=True)
        self.send('ack', seq=seq, rev=2, applied=True)
        self.assertEqual(self.s.sent, {seq: 1})
        self.assertEqual(self.s.counts['acks'], 0)
        self.send('ack', seq=seq, rev=1, applied=True)
        self.send('ack', seq=seq, rev=1, applied=True)
        # Deliberately send no more frames and no additional worker result.
        second = await action(self.messages)
        self.assertEqual((second['action'], second['rev'], second['prev_seq']), ('TAP:标签', 2, seq))
        self.assertGreater(second['seq'], seq)
        self.assertEqual((self.client.opened, self.s.counts['acks']), (1, 1))
        ack, _ = await self.worker.event('ack')
        self.assertEqual((ack['seq'], ack['applied']), (seq, True))

    async def test_done_before_last_ack_preserves_execution_evidence(self):
        seq = await self.first_action()
        self.worker.outputs.put_nowait(dict(op='done', prev_seq=seq))
        await asyncio.wait_for(self.worker.closed.wait(), 2)
        self.assertIn(seq, self.s.sent)
        self.send('ack', seq=seq, rev=1, applied=True)
        self.assertEqual(self.s.counts['accepted'], 1)
        self.assertFalse(self.s.sent)
        self.assertEqual(self.client.opened, 1)

    async def test_rejection_discards_buffered_candidate(self):
        seq = await self.pending_second()
        self.send('ack', seq=seq, rev=1, applied=False)
        await asyncio.wait_for(self.worker.closed.wait(), 2)
        self.assertEqual((self.s.counts['rejected'], self.s.counts['actions']), (1, 1))
        self.assertFalse(self.s.sent)

    async def test_stale_negative_ack_recomputes_on_same_stream_without_buffered_tap(self):
        seq = await self.pending_second()
        self.send('ack', seq=seq, rev=2, applied=False, stale=True)
        self.assertEqual(self.s.sent, {seq: 1})
        self.send('ack', seq=seq, rev=1, applied=False, stale=True)
        self.send('ack', seq=seq, rev=1, applied=False, stale=True)
        retry, image = await self.worker.event('retry')
        self.assertEqual(retry, dict(op='retry', seq=seq))
        self.assertIsNone(image)
        self.assertEqual((self.s.counts['acks'], self.s.counts['actions']), (1, 1))
        self.assertFalse(self.s.sent)
        self.assertFalse(self.worker.closed.is_set())
        # No new frame or instruction. Recompute from the already injected page.
        self.worker.propose(self.buffered_view, 'TAP:重新定位', prev_seq=seq, injections=2)
        packet = await action(self.messages)
        self.assertEqual((packet['iid'], packet['rev'], packet['action']), (1, 2, 'TAP:重新定位'))
        self.assertGreater(packet['seq'], seq)
        sent, _ = await self.worker.event('sent')
        self.assertEqual((sent['seq'], self.client.opened), (packet['seq'], 1))

    async def test_page_changes_again_before_ack_invalidate_buffered_tap(self):
        seq = await self.pending_second()
        self.send('tick', rev=3, at=1200)
        self.frame('green')
        await self.worker.event('stale')
        view, _ = await self.worker.event('frame')
        self.send('ack', seq=seq, rev=1, applied=True)
        await self.worker.event('ack')
        self.assertEqual(self.s.counts['actions'], 1)
        self.worker.propose(view, 'TAP:当前标签', injections=3, prev_seq=seq)
        second = await action(self.messages)
        self.assertEqual((second['action'], second['rev']), ('TAP:当前标签', 3))

    async def test_blink_reaches_vision_but_keeps_the_same_scene(self):
        def caret(color):
            image = Image.new('RGB', (90, 160), 'red')
            image.paste(color, (5, 10, 7, 40))
            self.s.counts['video'] += 1
            self.s.text_flow.frame(self.s.counts['video'], self.s.tick, time.monotonic(), image, image)
        caret('blue')
        changed, _ = await self.worker.event('frame')
        caret('red')
        repeated, _ = await self.worker.event('frame')
        self.assertGreater(repeated['frame_id'], changed['frame_id'])
        self.assertEqual(repeated['scene'], changed['scene'])
        self.frame('white')
        new, _ = await self.worker.event('frame')
        self.assertGreater(new['scene'], repeated['scene'])

    async def test_image_updates_in_same_revision_during_unfinished_decode(self):
        self.frame('red')
        self.frame('blue')
        second, image = await self.worker.event('frame')
        self.assertEqual((second['frame_id'], second['rev'], image.getpixel((0, 0))),
                         (3, 1, (0, 0, 255)))
        self.frame('white')
        third, _ = await self.worker.event('frame')
        self.assertGreater(third['version'], second['version'])
        self.assertEqual((self.client.opened, self.s.counts['decisions']), (1, 0))
        self.worker.propose(third, 'TAP:最后一帧', injections=3, during_decode=2)
        packet = await action(self.messages)
        self.assertEqual((packet['frame_id'], packet['during_decode']), (4, 2))

    async def test_worker_disconnect_stops_instead_of_replaying_pending_action(self):
        await self.pending_second()
        self.worker.outputs.put_nowait(ConnectionError('unexpected EOF'))
        self.assertEqual((await action(self.messages))['type'], 'error')
        await asyncio.wait_for(self.worker.closed.wait(), 2)
        self.assertEqual((self.client.opened, self.s.counts['actions']), (1, 1))
        self.assertFalse(self.s.sent)

    async def test_late_decode_of_old_view_cannot_issue_a_tap(self):
        self.send('tick', rev=2, at=1100)
        self.frame('white')
        view, image = await self.worker.event('frame')
        self.assertEqual((view['rev'], image.getpixel((0, 0))), (2, (255, 255, 255)))
        self.assertGreater(view['version'], self.first['version'])
        self.worker.propose(self.first, 'TAP:旧页面')
        stale, _ = await self.worker.event('stale')
        self.assertEqual(stale['frame_id'], self.first['frame_id'])
        self.worker.propose(view, 'TAP:新页面', injections=2, during_decode=1)
        packet = await action(self.messages)
        self.assertEqual((packet['action'], packet['rev'], packet['during_decode']), ('TAP:新页面', 2, 1))
        self.assertEqual(self.client.opened, 1)

    async def test_new_goal_supersedes_inflight_ack_and_closes_stream_on_stop(self):
        seq = await self.first_action()
        self.send('instruction', id=2, text='')
        self.send('instruction', id=3, text='回到桌面')
        self.send('instruction', id=3, text='重复')
        self.send('instruction', id=1, text='迟到')
        self.send('ack', seq=seq, rev=1, applied=True)
        new = await read(self.client.streams)
        view, _ = await new.event('frame')
        await asyncio.wait_for(self.worker.closed.wait(), 2)
        self.assertEqual((new.iid, new.goal, self.client.opened), (3, '回到桌面', 2))
        self.assertEqual(self.s.counts['acks'], 0)
        new.propose(view, 'TAP:桌面')
        packet = await action(self.messages)
        self.assertEqual((packet['action'], packet['iid']), ('TAP:桌面', 3))
        self.assertGreater(packet['seq'], seq)
        self.send('stop')
        await self.backend.close()
        self.assertTrue(new.closed.is_set())


class ContinuousRTC(unittest.IsolatedAsyncioTestCase):
    async def test_video_only_and_second_candidate_before_first_ack(self):
        self.enterContext(patch('aioice.ice.get_host_addresses', return_value=['127.0.0.1']))
        api = ScriptedAPI()
        worker = make_env(api)
        path = Path(self.enterContext(tempfile.TemporaryDirectory(dir='/tmp'))) / 'ctx.sock'
        await self.enterAsyncContext(await worker['continuous_bind'](path))
        client = ContextClient(path)
        backend = Backend(None, text_factory=lambda s: ContinuousFlow(s, client))
        self.addAsyncCleanup(backend.close)
        await backend.start()
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(peer.close)
        audio = peer.addTransceiver('audio', direction='sendonly')
        video = peer.addTransceiver('video', direction='sendonly')
        channel = peer.createDataChannel('dive', ordered=True)
        packets = asyncio.Queue()

        def send(kind, **fields):
            channel.send(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

        channel.on('open', lambda: send('start', mode='screen', input='text'))
        channel.on('message', lambda text: packets.put_nowait(json.loads(text)))
        async with asyncio.timeout(8):
            await peer.setLocalDescription(await peer.createOffer())
            sdp = await backend.answer(peer.localDescription.sdp)
            self.assertIn('vp8/90000', sdp.lower())
            await peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type='answer'))
            self.assertEqual((await read(packets))['input'], 'text')
            screen = SyntheticScreen()
            video.sender.replaceTrack(screen)
            send('tick', rev=1, at=1000)
            send('instruction', id=1, text='先点击下一页，再点击上海')
            first = await action(packets)
            self.assertEqual((first['action'], first['audio'], first['rev']), ('TAP:下一页', 0, 1))
            await api.draft.wait()
            send('tick', rev=2, at=1200)
            screen.level = 218
            # Withhold ACK until the real worker has finished the next action.
            flow = backend.session.text_flow
            while not flow.candidate or flow.candidate[0]['action'] != 'TAP:上海':
                await flow.changed.wait()
                await asyncio.sleep(0)
            self.assertEqual((backend.stats()['actions'], backend.stats()['acks']), (1, 0))
            self.assertEqual({view for view, _, _ in api.steps}, {(0, 1)})
            frames = api.steps[-1][1]
            self.assertLess(frames[0], 80)
            self.assertGreater(frames[-1], 160)
            send('ack', seq=first['seq'], rev=1, applied=True)
            second = await action(packets)
            self.assertEqual((second['rev'], second['action'], second['streamed']), (2, 'TAP:上海', True))
            self.assertEqual(second['ctx'], first['ctx'])
            self.assertEqual(second['prev_seq'], first['seq'])
            self.assertGreater(second['injections'], first['injections'])
            self.assertGreater(second['pre_ack_frames'], 0)
            self.assertGreater(second['pre_ack_tokens'], 0)
            self.assertGreater(second['pre_ack_candidates'], 0)
            self.assertEqual(second['context_rollovers'], 0)
            send('ack', seq=second['seq'], rev=2, applied=True)
            send('stop')
            await channel_closed(channel)
            await api.empty.wait()
        self.assertFalse(api.live)
        self.assertIsNone(audio.sender.track)
        stats = backend.stats()
        self.assertEqual((stats['actions'], stats['accepted'], stats['acks']), (2, 2, 2))
        self.assertEqual((stats['audio'], stats['audio_staged'], stats['audio_lost']), (0, 0, 0))
        self.assertGreaterEqual(stats['prepared'], 2)
