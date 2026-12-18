"""Synthetic tests for screen speech, staged interruption and Android ACKs."""
import asyncio
import base64
import io
import json
import struct
import time
import unittest
from unittest.mock import AsyncMock, Mock

from PIL import Image

from backend import Backend, _Picture
from qwen_actions import ActionEngine, _wire_action


def pcm(level=0):
    return base64.b64encode(struct.pack('<h', level) * 6400)


def frame(value, blink=False):
    image = Image.new('RGB', (216, 360), (value,) * 3)
    if blink:
        image.paste('white', (50, 100, 52, 123))
    buf = io.BytesIO()
    image.save(buf, format='JPEG')
    return base64.b64encode(buf.getvalue()).decode()


def ack(seq, rev=1, applied=True):
    return dict(type='ack', seq=seq, rev=rev, applied=applied)


class ActionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.infer = AsyncMock(return_value=[321, 432])
        self.asr = AsyncMock(return_value='arbitrary instruction')
        self.decide = AsyncMock(return_value=('TAP:打开@Demo', True))
        self.engine = ActionEngine(self.infer, self.asr, self.decide)
        await self.engine.ask('id', 0, mode='screen', step=400)
        self.addAsyncCleanup(self.engine.close)
        self.seq = 0

    async def turn(self, level=0, rev=1, value=40, feedback=None, jpeg=None):
        self.seq += 1
        r = await self.engine.ask('id', self.seq, rev=rev, pcm=pcm(level),
                                  jpeg=jpeg or frame(value), feedback=feedback)
        return r['action']

    async def first(self):
        self.assertEqual(await self.turn(850), 'WAIT')
        self.assertEqual(await self.turn(), 'TAP:打开@Demo')

    async def test_ack_and_two_stable_frames_after_each_step(self):
        await self.first()
        self.assertEqual(await self.turn(rev=2, value=90), 'WAIT')
        self.assertEqual(await self.turn(rev=2, value=90, feedback=ack(1)), 'WAIT')
        self.assertEqual(await self.turn(rev=2, value=90, feedback=ack(2, 2)), 'WAIT')
        self.assertEqual(await self.turn(rev=1, value=90, feedback=ack(2)), 'WAIT')
        self.assertEqual(await self.turn(rev=2, value=40), 'WAIT')
        self.assertEqual(await self.turn(rev=2, value=90), 'WAIT')
        same_picture = frame(120)
        self.assertEqual(await self.turn(rev=3, jpeg=same_picture), 'WAIT')
        self.assertEqual(await self.turn(rev=3, jpeg=same_picture), 'WAIT')
        self.decide.assert_awaited_once()
        self.decide.return_value = ('TAP:滑动@30,500,20,300', True)
        self.assertEqual(await self.turn(rev=3, jpeg=frame(120, True)), self.decide.return_value[0])
        _, instruction, previous = self.decide.await_args.args
        self.assertEqual(instruction, 'arbitrary instruction')
        self.assertEqual(previous, ['TAP:打开@Demo'])
        seq = self.seq
        self.assertEqual(await self.turn(rev=4, value=190, feedback=ack(seq, 3)), 'WAIT')
        self.decide.return_value = 'TAP:输入@hello @ world'
        self.assertEqual(await self.turn(rev=4, value=190), self.decide.return_value)
        self.assertEqual(self.decide.await_args.args[2], ['TAP:打开@Demo', 'TAP:滑动@30,500,20,300'])
        self.assertEqual(await self.turn(rev=5, value=200, feedback=ack(self.seq, 4)), 'WAIT')
        self.assertEqual(await self.turn(rev=5, value=200), 'WAIT')
        self.assertEqual(self.decide.await_count, 3)
        self.infer.assert_not_awaited()

    async def test_rejected_action_cannot_be_replayed(self):
        await self.first()
        for feedback in [ack(2, applied=False), ack(2), None, None]:
            self.assertEqual(await self.turn(rev=2, value=90, feedback=feedback), 'WAIT')
        self.decide.assert_awaited_once()
        self.assertEqual(self.engine.metrics['action_rejects'], 1)

    async def test_new_speech_clears_confirmed_history(self):
        await self.first()
        self.assertEqual(await self.turn(rev=2, value=90, feedback=ack(2)), 'WAIT')
        self.assertEqual(await self.turn(900, rev=2, value=90), 'WAIT')
        self.asr.return_value = '改口了'
        self.decide.return_value = 'TAP:返回'
        self.assertEqual(await self.turn(rev=2, value=90), 'TAP:返回')
        self.assertEqual(self.decide.await_args.args[1:], ('改口了', []))

    async def test_new_audio_during_decode_suppresses_late_result(self):
        await self.first()
        await self.turn(rev=2, value=90, feedback=ack(2))
        started, resume = asyncio.Event(), asyncio.Event()
        async def blocked(*args):
            started.set()
            await resume.wait()
            return 'TAP:old'
        self.decide.side_effect = blocked
        async with asyncio.timeout(2):
            decoding = asyncio.create_task(self.turn(rev=2, value=90))
            await started.wait()
            await self.engine.stage_audio('id', self.seq + 1, pcm(850))
            resume.set()
            self.assertEqual(await decoding, 'WAIT')
        self.assertEqual(self.engine.metrics['interrupted'], 1)
        self.decide.side_effect = None
        self.decide.return_value = 'TAP:new'
        await self.turn(850, rev=2, value=90)
        self.assertEqual(await self.turn(rev=2, value=90), 'TAP:new')
        self.assertEqual(self.decide.await_args.args[2], [])

    async def test_manual_task_and_other_modes(self):
        self.assertEqual(await self.turn(), 'WAIT')
        self.engine.task = 'just text'
        self.assertEqual(await self.turn(), 'TAP:打开@Demo')
        self.asr.assert_not_awaited()
        await self.engine.ask('id', -1)
        await self.engine.ask('id2', 0, mode='target', step=400)
        result = await self.engine.ask('id2', 1, jpeg=frame(30), pcm='', rev=1)
        self.assertEqual(result['action'], 'TAP:坐标@321,432')
        await self.engine.ask('id2', -1)
        self.asr.return_value = 'blue'
        await self.engine.ask('id3', 0, mode='board', step=400)
        result = await self.engine.ask('id3', 1, jpeg=frame(30), pcm=pcm(800), rev=1)
        self.assertEqual(result['action'], 'LEFT')
        self.decide.assert_awaited_once()
        await self.engine.ask('id3', -1)
        await self.engine.ask('id', 0, mode='screen', step=400)
        self.assertEqual(await self.turn(rev=2, value=100, feedback=ack(2)), 'WAIT')
        self.assertEqual(await self.turn(rev=2, value=100), 'WAIT')

    async def test_original_receiver_forwards_matching_ack(self):
        backend = Backend(self.engine)
        await backend.start()
        self.addAsyncCleanup(backend.close)
        session = await backend._new(use_stun=False)
        session.sid, session.mode = 'id', 'screen'
        session.channel = Mock(readyState='open', bufferedAmount=0)
        self.engine.task = 'intent'
        async def send(seq, rev, value):
            t = time.monotonic()
            tick = (rev, 100 * seq, t)
            picture = _Picture(seq, tick, t, t, frame(value), None, t)
            await session.infer(seq, picture, tick, bytes(12800), t, 0)
            return json.loads(session.channel.send.call_args.args[0])['action']
        self.assertEqual(await send(1, 1, 10), 'TAP:打开@Demo')
        session.message(json.dumps(ack(1)))
        self.assertEqual(await send(2, 2, 90), 'WAIT')
        self.decide.return_value = 'TAP:坐标@400,300'
        self.assertEqual(await send(3, 2, 90), self.decide.return_value)
        self.assertEqual(session.counts['acks'], 1)

    def test_wire_format_only(self):
        for value in [None, 'TAP:', 'not a command', 'TAP:x\ny', 'TAP:' + 'X'*1001,
                      ('TAP:test', 'yes'), ('WAIT', True)]:
            self.assertEqual(_wire_action(value), ('WAIT', False))
        self.assertEqual(_wire_action('TAP:位置无关'), ('TAP:位置无关', False))
        self.assertEqual(_wire_action(('STOP', True)), ('STOP', False))
