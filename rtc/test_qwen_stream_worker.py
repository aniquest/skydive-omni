"""Exercise the streaming IPC and cache lifecycle without a model or device."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import qwen_policy_job as policy
from qwen_client import QwenClient
from qwen_worker_job import dive_start


class IDs(list):
    def __getitem__(self, index):
        value = super().__getitem__(index)
        return IDs(value) if isinstance(index, slice) else value

    def tolist(self):
        return list(self)


class Tokenizer:
    eos_token_id = 0
    all_special_ids = [0]

    @staticmethod
    def encode(text, **kwargs):
        return list(map(ord, text.replace(policy._DIVE_TOOLS, 'tool-schema')))

    @staticmethod
    def decode(ids):
        return ''.join(map(chr, ids))

    @staticmethod
    def apply_chat_template(*args, **kwargs):
        return [-1]


def parts(w, h):
    return [500, w, h], 'assistant', None


def prepare(frame, command, lead):
    header, tail, _ = parts(*frame.size)
    ids = IDs(header + Tokenizer.encode(command + tail + lead))
    return dict(input_ids=ids, mm_token_type_ids=IDs([0]*len(ids)),
                pixel_values=frame.getpixel((0, 0)))


class FakeApi:
    def __init__(self):
        self.live = set()
        self.staged, self.prompts = [], []
        self.entered, self.resume = asyncio.Event(), asyncio.Event()
        self.resume.set()
        self.output = 'tap",[123,456]]'
        self.extra_steps = self.steps = 0
        self.intent = '2'
        self.freed = asyncio.Event()

    async def create_block(self):
        block = type('Block', (), {})()
        self.live.add(block)
        return block

    async def free_block(self, block):
        self.live.remove(block)
        self.freed.set()

    async def forward(self, input_ids, cache_view, return_logits=True, **kwargs):
        assert set(cache_view) <= self.live
        current = cache_view[-1]
        if not return_logits:
            current.ids = list(input_ids)
            self.staged.append(current)
            return
        if input_ids == [-1]:
            return ord(self.intent)
        if len(input_ids) > 1:
            header = cache_view[0].ids if len(cache_view) > 1 else []
            self.prompts.append(header + list(input_ids))
            current.out = iter(map(ord, self.output))
            self.entered.set()
            await self.resume.wait()
        self.steps += 1
        result = next(current.out, 0)
        self.extra_steps += int(result == 0)
        return result


class TestStreamWorker(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fake = FakeApi()
        self.enterContext(patch.multiple(
            policy, create=True, api=self.fake, tok=Tokenizer(),
            fit=lambda im, budget: im, mparts=parts, mprep=prepare, pick=lambda out: out))
        home = self.enterContext(tempfile.TemporaryDirectory(dir='/tmp'))
        path = Path(home) / 'live.sock'
        await self.enterAsyncContext(await dive_start(path, None, decide=policy.dive_policy))
        self.client = QwenClient(path)
        self.frame = Image.new('RGB', (64, 96), 'black')

    async def test_fused_budget_and_exception_release(self):
        first, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def submit(ids):
            calls.append(len(ids))
            if len(ids) == 450:
                first.set()
                await release.wait()
                raise ValueError("synthetic GPU failure")

        with patch.object(self.fake, 'forward', submit), patch.object(
                policy, '_dive_slots', asyncio.Condition()):
            large = asyncio.create_task(policy._prefill([0] * 450))
            await asyncio.wait_for(first.wait(), 1)
            prompt = asyncio.create_task(policy._prefill([0] * 120))
            await asyncio.wait_for(policy._prefill([0] * 62), 1)
            self.assertEqual(calls, [450, 62])
            release.set()
            with self.assertRaises(ValueError):
                await large
            await asyncio.wait_for(prompt, 1)
            self.assertEqual(calls, [450, 62, 120])
            self.assertEqual((policy._dive_rows, policy._dive_jobs), (0, 0))

    def test_history_matches_output_schema(self):
        for tool in [['click', '一个选项'], ['launch', '示例'], ['type', 'A@B'],
                     ['tap', [100, 320]], ['swipe', [10, 20, 30, 40]], ['home']]:
            wire = policy._dive_output(policy.json.dumps(tool))
            self.assertEqual(policy._prior(wire), tool)

    async def test_prefix_is_exact_and_contains_no_previous_command(self):
        self.assertTrue(await self.client.stage(self.frame))
        self.assertTrue(await self.client.stage(self.frame.copy()))
        for text in ('打开时钟', '点击秒表'):
            self.assertEqual(await self.client.decide(self.frame, text, []),
                             ('TAP:坐标@123,456', True))
            command = policy._DIVE_TOOLS + '\n{"目标":"' + text + '","已执行":[]}'
            full = prepare(self.frame, command, '["')['input_ids']
            self.assertEqual(self.fake.prompts[-1], full)
        self.assertEqual(self.client.metrics['stage_prefills'], 1)
        self.assertEqual(self.client.metrics['cache_hits'], 2)
        self.assertEqual(self.fake.extra_steps, 0)
        self.assertEqual(len(self.client.times), 2)
        self.frame.putpixel((0, 0), (1, 2, 3))
        await self.client.decide(self.frame, '另一个画面', [])
        self.assertEqual(self.client.metrics['cache_misses'], 1)

    async def test_stage_during_decode_does_not_free_its_pinned_frame(self):
        self.fake.resume.clear()
        async with asyncio.timeout(2):
            await self.client.stage(self.frame)
            decision = asyncio.create_task(self.client.decide(self.frame, '打开设置', []))
            await self.fake.entered.wait()
            next_frame = Image.new('RGB', self.frame.size, 'white')
            self.assertTrue(await self.client.stage(next_frame))
            self.assertTrue(set(self.fake.staged) <= self.fake.live)
            self.fake.resume.set()
            await decision
        self.assertEqual(self.fake.live, {self.fake.staged[1]})

    async def test_abort_stops_at_token_boundary(self):
        self.fake.resume.clear()
        async with asyncio.timeout(2):
            task = asyncio.create_task(self.client.decide(self.frame, '先做这项', []))
            await self.fake.entered.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            # A separate stage request proves the loop has observed IPC traffic.
            await self.client.stage(self.frame)
            self.fake.resume.set()
            answer = await self.client.decide(self.frame, '改一下', [])
        self.assertEqual(answer, ('TAP:坐标@123,456', True))
        self.assertEqual(self.fake.steps, len(self.fake.output) + 1)

    async def test_expiry_and_incomplete_or_irrelevant_calls(self):
        with patch.object(policy._DiveStream, 'idle_seconds', 0.01):
            await self.client.stage(self.frame)
            await asyncio.wait_for(self.fake.freed.wait(), 1)
            self.assertFalse(self.fake.live)
        for generation, intent, expected in [
                ('type","[a]b"]', '1', 'TAP:输入@[a]b'),
                ('tap",[42,77]', '1', 'WAIT'),
                ('home",""]', '0', 'WAIT')]:
            self.fake.output, self.fake.intent = generation, intent
            self.assertEqual(await self.client.decide(self.frame, '示例', []), (expected, False))
        self.assertFalse(self.fake.live)
