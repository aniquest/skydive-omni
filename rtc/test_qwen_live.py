"""Protocol-only tests. No phone, model, microphone, Internet, or user media."""
import asyncio
import base64
import io
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from qwen_live import LiveEngine, PartialBoard
from qwen_peer import _board_task, _qwen_action
from qwen_worker_job import dive_start
from qwen_client import QwenClient


def frames(value):
    return struct.pack('<h', value) * 6400


class TestLive(unittest.IsolatedAsyncioTestCase):
    async def test_stalled_write_is_bounded_and_next_session_can_run(self):
        client = QwenClient('/unused')
        client.request_timeout = 0.08
        reader, writer = asyncio.StreamReader(), Mock()
        blocked = asyncio.Event()
        writer.drain = blocked.wait
        writer.wait_closed = AsyncMock(side_effect=AssertionError('Unbounded close'))
        image = Image.new('RGB', (432, 960))
        serial = asyncio.Lock()

        async def run():
            async with serial:
                return await client.infer(image, 'tap')

        with patch('asyncio.open_unix_connection', AsyncMock(return_value=(reader, writer))):
            async with asyncio.timeout(1):
                with self.assertRaises(TimeoutError):
                    await run()
                writer.transport.abort.assert_called_once()
                self.assertFalse(serial.locked())
                blocked.set()
                reader.feed_data(b'{"xy":[123,456],"ms":170}\n')
                self.assertEqual(await run(), [123, 456])
                self.assertEqual(writer.transport.abort.call_count, 2)
                writer.wait_closed.assert_not_called()

    async def test_cancel_during_response_discards_socket(self):
        client = QwenClient('/unused')
        reader, writer = asyncio.StreamReader(), Mock()
        waiting = asyncio.Event()
        async def ready():
            waiting.set()
        writer.drain = ready
        with patch('asyncio.open_unix_connection', AsyncMock(return_value=(reader, writer))):
            async with asyncio.timeout(1):
                task = asyncio.create_task(client.infer(Image.new('RGB',(24,24)), 'tap'))
                await waiting.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                writer.transport.abort.assert_called_once()

    async def test_partial_speech_early_once(self):
        async def transcript(pcm):
            return 'which side is the blue button' if len(pcm) >= 3*12800 else 'which'
        metrics = {'asr_calls':0}
        buf = PartialBoard(transcript)
        answers = [await buf.run(frames(a), metrics) for a in [700]*6+[0]+[700]*4+[0]]
        self.assertEqual([i for i, x in enumerate(answers) if x], [2, 9])
        self.assertEqual(answers[2], 'Click the blue button.')
        self.assertEqual(metrics['asr_calls'], 6)
        self.assertEqual(_board_task('点击红色按钮'), 'Click the red button.')
        self.assertFalse(_board_task('红色还是蓝色'))
        self.assertEqual(_qwen_action('screen', [400, 1020]), 'WAIT')

    async def test_screen_waits_for_endpoint_and_resets(self):
        calls = []
        async def dummy_infer(im, text):
            calls.append(text)
            return [272, 715]
        async def dummy_asr(pcm):
            return '点数字七'
        buf = io.BytesIO()
        Image.new('RGB', (20, 50)).save(buf, 'JPEG')
        jpeg = base64.b64encode(buf.getvalue()).decode()
        e = LiveEngine(dummy_infer, dummy_asr)
        await e.ask('t', 0, mode='screen', step=400)
        async def run(step, volume):
            r = await e.ask('t', step, pcm=base64.b64encode(frames(volume)), jpeg=jpeg)
            return r['action']
        self.assertEqual(await run(1, 720), 'WAIT')
        self.assertEqual(await run(2, 0), 'TAP:坐标@272,715')
        self.assertEqual(await run(3, 0), 'WAIT')
        await e.ask('t', -1)
        await e.ask('t2', 0, mode='target', step=400)
        self.assertEqual(await run(1, 0), 'TAP:坐标@272,715')
        self.assertEqual(calls, ['点数字七','Click the center of the blue square.'])

    async def test_socket_routes(self):
        async def mobile(im, text):
            self.assertEqual(text, '点数字二')
            return [920, 383], {}
        async def fast(im, color):
            self.assertEqual(im.size, (224,224))
            self.assertEqual(color,'blue')
            return [23.2, 220], {}
        with tempfile.TemporaryDirectory(dir='/tmp') as home:
            path = Path(home) / 'q.sock'
            img = Image.new('RGB',(64,64))
            async with await dive_start(path, mobile, fast):
                c = QwenClient(path, fast=True)
                self.assertEqual(await c.infer(img, '点数字二'), [920,383])
                self.assertEqual(await c.infer(img, 'Click the center of the blue square.'), [23,220])
                self.assertEqual(len(c.times), 2)
