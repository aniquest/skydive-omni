"""Synthetic WebRTC inputs and an in-memory streaming stub. No model or device."""
import asyncio
import base64
import io
import json
import threading
import time
import unittest
from fractions import Fraction
from unittest.mock import patch

from aiortc import VideoStreamTrack
from aiortc.codecs.vpx import Vp8Decoder, Vp8Encoder, VpxPayloadDescriptor
from aiortc.jitterbuffer import JitterFrame
from av import AudioFrame, VideoFrame
from PIL import Image

from backend import Backend, _Picture, _prepare_picture
from test_backend import Client


def tagged(rev, side=448, background='white'):
    strip = side // 16
    image = Image.new('RGB', (side, side + strip), background)
    for i in range(16):
        color = 'white' if rev & (32768 >> i) else 'black'
        image.paste(color, (i*strip, 0, (i+1)*strip, strip))
    return VideoFrame.from_image(image)


class Metadata(unittest.TestCase):
    def test_rev16_survives_vp8_and_is_removed_from_input(self):
        encoder, decoder = Vp8Encoder(), Vp8Decoder()
        for i, rev in enumerate((1, 2, 3, 4, 511, 512, 40801, 65535)):
            frame = tagged(rev)
            frame.pts, frame.time_base = i*6000, Fraction(1, 90000)
            payloads, timestamp = encoder.encode(frame)
            data = b''.join(VpxPayloadDescriptor.parse(packet)[1] for packet in payloads)
            decoded, = decoder.decode(JitterFrame(data=data, timestamp=timestamp))
            jpeg, tag = _prepare_picture(decoded, True)
            self.assertEqual(tag, rev)
            with Image.open(io.BytesIO(base64.b64decode(jpeg))) as picture:
                self.assertEqual(picture.size, (448, 448))
                self.assertGreater(picture.convert('L').getextrema()[0], 220)

    def test_invalid_header(self):
        for image in (Image.new('RGB', (448, 448)), Image.new('RGB', (448, 476), 'gray')):
            self.assertEqual(_prepare_picture(VideoFrame.from_image(image), True), (None, None))


class Channel:
    readyState = 'open'
    bufferedAmount = 0

    def __init__(self):
        self.messages = asyncio.Queue()

    def send(self, text):
        self.messages.put_nowait(json.loads(text))

    async def read(self):
        return await asyncio.wait_for(self.messages.get(), 2)


class Pictures:
    kind = 'video'

    def __init__(self):
        self.frames = asyncio.Queue()

    async def recv(self):
        return await self.frames.get()


class Speech(Pictures):
    kind = 'audio'

    def push(self, sample):
        frame = AudioFrame(format='s16', layout='mono', samples=6400)
        frame.sample_rate = 16000
        raw = sample.to_bytes(2, 'little') * frame.samples
        frame.planes[0].update(raw)
        self.frames.put_nowait(frame)
        return base64.b64encode(raw).decode('ascii')


class Streaming:
    streaming = True
    broken = False

    def __init__(self):
        self.finish = asyncio.Event()
        self.release_stage = asyncio.Event()
        self.calls = []
        self.staged = []
        self.audio = []

    async def start(self):
        pass

    async def close(self):
        pass

    async def stage(self, sid, jpeg):
        self.staged.append((time.monotonic(), jpeg))
        await self.release_stage.wait()

    async def stage_audio(self, sid, seq, pcm):
        self.audio.append((sid, seq, pcm))

    async def ask(self, sid, seq, **fields):
        if seq == 0:
            return dict(ready=True, step=fields['step'])
        if seq < 0:
            return {}
        self.calls.append(fields)
        event = fields['on_event']
        event(dict(phase='decoding', action='TAP:坐标@0,0'))
        if seq == 1:
            await asyncio.to_thread(event, dict(phase='ready', action='TAP:坐标@123,456'))
            event(dict(phase='ready', action='TAP:坐标@999,999'))
            await self.finish.wait()
            return dict(action='TAP:坐标@111,222', ms=321, yielded=True)
        return dict(action='WAIT', phase='decoding')


class AsyncInput(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = Streaming()
        self.backend = Backend(self.engine)
        self.addAsyncCleanup(self.backend.close)
        self.addCleanup(self.engine.finish.set)
        await self.backend.start()
        self.session = await self.backend._new()
        self.channel = self.session.channel = Channel()
        self.video = Pictures()
        self.session.track(self.video)

    def send(self, **msg):
        self.session.message(json.dumps(msg))

    async def start(self, target=True):
        if target:
            self.send(type='start', mode='target', frame_tag='rev16')
        else:
            self.send(type='start', mode='screen')
        self.assertEqual(await self.channel.read(), dict(type='ready', step=400))

    async def push(self, rev):
        before = self.session.counts['prepared']
        self.video.frames.put_nowait(tagged(rev, background=(32, rev % 256, rev*15 % 256)))
        async with asyncio.timeout(2):
            while self.session.counts['prepared'] == before:
                await asyncio.sleep(.001)

    async def test_video_only_early_action_once_and_reordered_ticks(self):
        await self.start()
        self.send(type='tick', rev=7, at=123)
        await self.push(7)
        first = await self.channel.read()
        self.assertEqual((first['seq'], first['rev'], first['action']), (1, 7, 'TAP:坐标@123,456'))
        self.assertEqual((first['audio'], first['frame_id'], first['streamed']), (0, 1, True))
        self.assertEqual(self.engine.calls[0]['pcm'], '')
        self.assertIsNone(self.session.audio_staging)
        self.assertFalse(self.engine.finish.is_set())
        self.assertEqual(self.engine.staged[0][1], self.engine.calls[0]['jpeg'])
        self.send(type='ack', seq=1, rev=7, applied=True, ignored='discard')
        self.send(type='tick', rev=8, at=345)
        # A packet from rev 7 arrives after the new tick, while decode is still busy.
        await self.push(7)
        self.engine.finish.set()
        await self.push(7)
        self.assertEqual(len(self.engine.calls), 1)
        await self.push(8)
        second = await self.channel.read()
        self.assertEqual((second['seq'], second['rev'], second['action']), (2, 8, 'WAIT'))
        self.assertEqual(self.engine.calls[1]['feedback'], dict(type='ack', seq=1, rev=7, applied=True))
        # Now a fresh frame arrives before its own tick. No extra frame required.
        await self.push(9)
        self.assertEqual(len(self.engine.calls), 2)
        self.send(type='tick', rev=9, at=678)
        third = await self.channel.read()
        self.assertEqual((third['seq'], third['rev'], third['at']), (3, 9, 678))
        self.assertIsNone(self.engine.calls[2]['feedback'])
        self.assertTrue(self.channel.messages.empty())
        self.assertEqual(self.backend.stats()['model_ms'], 321)
        self.assertEqual(self.backend.stats()['streamed'], 1)
        # A blocked stage did not block a turn. Only the newest frame is staged next.
        self.engine.release_stage.set()
        async with asyncio.timeout(1):
            while len(self.engine.staged) < 2:
                await asyncio.sleep(.005)
        self.assertGreaterEqual(self.engine.staged[1][0] - self.engine.staged[0][0], .195)
        self.assertEqual(self.engine.staged[1][1], self.engine.calls[2]['jpeg'])
        self.assertNotEqual(self.engine.staged[0][1], self.engine.staged[1][1])

    async def test_negative_ack_retries_on_next_fresh_picture(self):
        await self.start()
        self.send(type='tick', rev=1, at=1)
        await self.push(1)
        await self.channel.read()
        await self.push(1)
        self.send(type='ack', seq=1, rev=1, applied=False)
        self.engine.finish.set()
        await self.push(1)
        row = await self.channel.read()
        self.assertEqual((row['seq'], row['rev'], row['frame_id']), (2, 1, 3))
        self.assertFalse(self.engine.calls[1]['feedback']['applied'])
        self.assertFalse(self.session.closing)

    async def test_slow_conversion_discards_pending_frames_and_stage_failure_is_optional(self):
        started, resume = threading.Event(), threading.Event()

        def prepare(frame, tagged):
            started.set()
            if not resume.wait(2):
                raise AssertionError('timeout waiting for synthetic input')
            return _prepare_picture(frame, tagged)

        async def failing_stage(sid, jpeg):
            raise RuntimeError('no staging available')

        self.engine.stage = failing_stage
        await self.start()
        self.send(type='tick', rev=11, at=500)
        with patch('backend._prepare_picture', prepare):
            self.video.frames.put_nowait(tagged(9))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 1))
                self.video.frames.put_nowait(tagged(10))
                self.video.frames.put_nowait(tagged(11))
                async with asyncio.timeout(1):
                    while self.session.counts['video'] < 3:
                        await asyncio.sleep(.001)
            finally:
                resume.set()
            row = await self.channel.read()
        self.assertEqual((row['frame_id'], row['rev']), (3, 11))
        self.assertEqual(self.session.counts['replaced'], 1)
        self.assertEqual(self.session.counts['prepared'], 2)
        self.assertGreater(self.session.counts['stage_errors'], 0)
        self.assertFalse(self.session.closing)

    async def test_audio_selects_historical_image_and_screen_needs_no_ack(self):
        await self.start(target=False)
        now = time.monotonic()
        tick = (20, 555, now-.6)
        for i, t in enumerate((now-.5, now-.3, now-.1), 1):
            self.session.pictures.append(_Picture(i, tick, t, t, 'picture%d' % i, None, t+.002))
        for end in (now-.26, now-.05):
            self.session.arrivals.append((end, end))
            self.session.queue.put_nowait(bytes(400*32))
        first = await self.channel.read()
        self.assertEqual((first['sync_ms'], first['prep_ms'], first['frame_id']), (40, 2, 2))
        self.assertGreaterEqual(first['queue_ms'], 260)
        self.assertEqual(self.engine.calls[0]['jpeg'], 'picture2')
        self.engine.finish.set()
        second = await self.channel.read()
        self.assertEqual((second['rev'], second['frame_id'], second['sync_ms']), (20, 3, 50))
        self.assertEqual(self.engine.calls[1]['jpeg'], 'picture3')
        self.assertIsNone(self.engine.calls[1]['feedback'])

    async def test_ordered_audio_stages_while_previous_turn_is_decoding(self):
        await self.start(target=False)
        self.send(type='tick', rev=1, at=1)
        await self.push(1)
        speech = Speech()
        self.session.track(speech)
        first = speech.push(123)
        self.assertEqual((await self.channel.read())['seq'], 1)
        second = speech.push(456)
        async with asyncio.timeout(1):
            while self.session.counts['audio_staged'] < 2:
                await asyncio.sleep(.001)
        self.assertEqual(self.engine.audio, [(self.session.sid, 1, first), (self.session.sid, 2, second)])
        self.assertEqual(len(self.engine.calls), 1)
        self.engine.finish.set()
        self.assertEqual((await self.channel.read())['seq'], 2)
        self.assertEqual([row['pcm'] for row in self.engine.calls], [first, second])
        self.assertEqual(self.session.counts['yielded'], 1)

    async def test_audio_stage_overflow_or_failure_does_not_drop_normal_input(self):
        resume = asyncio.Event()
        staged = []
        async def slow(sid, seq, pcm):
            staged.append(seq)
            if seq == 1:
                await resume.wait()
            if seq == 2:
                raise RuntimeError('temporary cache failure')

        self.engine.stage_audio = slow
        self.engine.finish.set()
        await self.start(target=False)
        self.send(type='tick', rev=1, at=1)
        await self.push(1)
        speech = Speech()
        self.session.track(speech)
        overflow = self.session.audio_staging.maxsize + 2
        for seq in range(1, overflow + 1):
            raw = speech.push(seq)
            self.assertEqual((await self.channel.read())['seq'], seq)
            self.assertEqual(self.engine.calls[-1]['pcm'], raw)
        self.assertEqual(staged, [1])
        self.assertEqual(self.session.counts['audio_stage_dropped'], 1)
        self.assertEqual(self.session.counts['overruns'], 0)
        resume.set()
        async with asyncio.timeout(1):
            while len(staged) < overflow - 1:
                await asyncio.sleep(.001)
        self.assertEqual(self.session.counts['audio_stage_errors'], 1)
        raw = speech.push(overflow + 1)
        self.assertEqual((await self.channel.read())['seq'], overflow + 1)
        self.assertEqual(staged, [*range(1, overflow), overflow + 1])
        self.assertEqual(self.engine.calls[-1]['pcm'], raw)
        self.assertEqual(self.session.counts['audio_staged'], overflow - 1)

    async def test_audio_burst_catches_up_without_losing_samples_or_renumbering(self):
        self.engine.batch_audio = True
        self.engine.release_stage.set()
        original_ask = self.engine.ask

        async def slow(sid, seq, **fields):
            if seq > 1:
                await asyncio.sleep(.012)
            return await original_ask(sid, seq, **fields)

        self.engine.ask = slow
        await self.start(target=False)
        self.send(type='tick', rev=1, at=1)
        await self.push(1)
        speech = Speech()
        self.session.track(speech)
        originals = [speech.push(1)]
        rows = [await self.channel.read()]
        self.assertEqual(rows[0]['seq'], 1)
        originals.extend(speech.push(i) for i in range(2, 15))
        async with asyncio.timeout(1):
            while not self.session.counts['backpressure']:
                await asyncio.sleep(.001)
        self.assertTrue(self.session.queue.full())
        self.assertFalse(self.session.closing)
        await self.push(1)
        async with asyncio.timeout(1):
            while not self.session.counts['stage_skipped']:
                await asyncio.sleep(.001)
        self.engine.finish.set()
        while rows[-1]['seq'] < len(originals):
            rows.append(await self.channel.read())
        self.assertEqual(rows[1]['seq'], 4)
        self.assertFalse(self.session.closing)
        self.assertTrue(self.session.queue.empty())
        self.assertEqual(self.session.counts['overruns'], 0)
        self.assertEqual(self.session.counts['max_queue_ms'], 2000)
        self.assertEqual(self.session.counts['max_batch'], 3)
        self.assertEqual(self.session.counts['merged_units'], len(originals)-len(rows))
        self.assertEqual(self.session.counts['responses'], len(rows))
        self.assertEqual(self.session.counts['mean_ms'], round(sum(row['ms'] for row in rows)/len(rows)))
        previous = batches = 0
        for row, call in zip(rows, self.engine.calls, strict=True):
            seq = row['seq']
            self.assertIn(seq-previous, (1, 2, 3))
            batches += seq-previous > 1
            self.assertEqual(base64.b64decode(call['pcm'], validate=True),
                             b''.join(base64.b64decode(s) for s in originals[previous:seq]))
            self.assertTrue(call['jpeg'])
            previous = seq
        self.assertEqual(self.session.counts['batched_calls'], batches)
        self.assertEqual([(seq, pcm) for _, seq, pcm in self.engine.audio], list(enumerate(originals, 1)))

    async def test_close_cancels_backpressured_receiver(self):
        self.engine.batch_audio = True
        await self.start(target=False)
        self.send(type='tick', rev=1, at=1)
        await self.push(1)
        speech = Speech()
        self.session.track(speech)
        speech.push(1)
        await self.channel.read()
        for sample in range(self.session.queue.maxsize + 1):
            speech.push(sample)
        async with asyncio.timeout(1):
            while not self.session.counts['backpressure']:
                await asyncio.sleep(.001)
        await asyncio.wait_for(self.session.stop(), 1)
        self.assertTrue(self.session.drains['audio'].done())
        self.assertFalse(self.session.arrivals)
        self.assertTrue(self.channel.messages.empty())

    async def test_batch_limits_and_last_audio_timestamp_choose_the_picture(self):
        self.engine.batch_audio = True
        for step, expected in ((400, 3), (500, 2), (1000, 2)):
            with self.subTest(step=step):
                backend = Backend(self.engine, step=step)
                self.addAsyncCleanup(backend.close)
                await backend.start()
                session = await backend._new()
                session.mode = 'screen'
                now = time.monotonic()
                for i in range(1, 5):
                    t = now - (5-i)*.1
                    tick = (i, 1000+i, t)
                    session.pictures.append(_Picture(i, tick, t, t, 'jpeg', None, t))
                    if not session.queue.full():
                        session.queue.put_nowait(bytes([i])*(32*step))
                        session.arrivals.append((t+.02, t+.02))
                units, picture, tick, pcm, queued, sync = await session.next_input()
                self.assertEqual((units, picture.number, tick[0], sync), (expected, expected, expected, 20))
                self.assertEqual(pcm, b''.join(bytes([i])*(32*step) for i in range(1, expected+1)))
                self.assertAlmostEqual(queued, now-.38)


class TaggedClient(Client):
    def send(self, **fields):
        if fields['type'] == 'start':
            fields['frame_tag'] = 'rev16'
        super().send(**fields)

    async def ticks(self):
        self.rev = 5
        while self.channel.readyState == 'open':
            self.send(type='tick', rev=self.rev, at=10000+self.rev)
            await asyncio.sleep(.1)


class TargetLoopback(unittest.IsolatedAsyncioTestCase):
    async def test_vp8_sctp_no_audio_track_and_no_ack_deadlock(self):
        self.enterContext(patch('aioice.ice.get_host_addresses', return_value=['127.0.0.1']))
        engine = Streaming()
        backend = Backend(engine)
        self.addAsyncCleanup(backend.close)
        self.addCleanup(engine.finish.set)
        await backend.start()
        client = TaggedClient(backend, 'target')
        self.addAsyncCleanup(client.close)

        class Video(VideoStreamTrack):
            async def recv(self):
                pts, clock = await self.next_timestamp()
                frame = tagged(client.rev)
                frame.pts, frame.time_base = pts, clock
                return frame

        with patch('test_backend.Video', Video), patch('test_backend.AudioStreamTrack', return_value=None):
            await client.open()
        first = await client.read()
        self.assertEqual((first['action'], first['rev'], first['audio']), ('TAP:坐标@123,456', 5, 0))
        self.assertTrue(first['streamed'])
        engine.finish.set()
        # A legacy client can continue on the same revision without acknowledgements.
        retry = await client.read()
        self.assertEqual((retry['seq'], retry['rev'], retry['action']), (2, 5, 'WAIT'))
        self.assertGreater(retry['frame_id'], first['frame_id'])
        self.assertGreater(backend.stats()['video'], 2)
        self.assertEqual(backend.stats()['audio'], 0)


if __name__ == '__main__':
    unittest.main()
