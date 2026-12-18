"""Drive the real continuous worker socket with a scripted, CPU-only cache API."""
import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from qwen_continuous import ContextClient


class Tokenizer:
    eos_token_id = 0
    all_special_ids = [0]

    @staticmethod
    def encode(text, **kwargs):
        return list(map(ord, text))

    @staticmethod
    def decode(ids, **kwargs):
        return ''.join(map(chr, ids))

    @staticmethod
    def convert_tokens_to_ids(value):
        return {'<|vision_start|>': 500, '<|vision_end|>': 502}[value]


class IDs(list):
    def __getitem__(self, key):
        result = super().__getitem__(key)
        return IDs(result) if isinstance(key, slice) else result

    def tolist(self):
        return list(self)


def parts(w, h):
    return [503, 500, 501, 502], 'assistant', [[1, 2, 2]]


def prepare(frame, command, lead):
    header, tail, grid = parts(*frame.size)
    ids = IDs(header + Tokenizer.encode(command + tail + lead))
    return dict(input_ids=ids, mm_token_type_ids=IDs(int(i == 501) for i in ids),
                image_grid_thw=grid, pixel_values=frame.getpixel((0, 0)))


class ScriptedAPI:
    """Record the actual cache view and visible frame at each model step."""
    def __init__(self):
        self.engine = SimpleNamespace(max_seq_len=8192)
        self.blocks, self.live, self.steps = [], [], []
        self.entered, self.release, self.empty = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self.release.set()
        self.draft = asyncio.Event()
        self.program = (['click', '下一页'], ['click', '上海'], ['done'])
        self.tokens = iter(())

    async def create_block(self):
        block = SimpleNamespace(block_id=len(self.blocks), num_tokens=0, token_ids=[], frames=[])
        self.blocks.append(block)
        self.live.append(block)
        return block

    async def free_block(self, block):
        self.live.remove(block)
        if not self.live:
            self.empty.set()

    async def forward(self, input_ids, cache_view, return_logits=True, **kwargs):
        assert all(b in self.live for b in cache_view)
        target = cache_view[-1]
        ids = list(input_ids)
        assert 0 < len(ids) <= 512
        assert sum(b.num_tokens for b in cache_view) + len(ids) <= self.engine.max_seq_len
        target.token_ids.extend(ids)
        target.num_tokens += len(ids)
        if 'pixel_values' in kwargs:
            assert len(cache_view) == 1
            assert ids == ([500, 501, 502] if target.frames else [503, 500, 501, 502])
            assert list(kwargs['mm_token_type_ids']) == [int(i == 501) for i in ids]
            target.frames.append(kwargs['pixel_values'][0])
        if not return_logits:
            return
        view = tuple(b.block_id for b in cache_view)
        self.steps.append((view, tuple(cache_view[0].frames), ids))
        if Tokenizer.decode(ids).endswith('["'):
            red = cache_view[0].frames[-1]
            page = 2 if red >= 240 else int(red >= 128)
            call = self.program[page]
            if page == 0 and self.entered.is_set():
                call = ['click', '旧页面']
                self.draft.set()
            raw = json.dumps(call, ensure_ascii=False, separators=(',', ':'))
            self.tokens = iter(map(ord, raw.removeprefix('["')))
        elif not self.entered.is_set():
            self.entered.set()
            await self.release.wait()
        await asyncio.sleep(0)
        return next(self.tokens, 0)


def make_env(api):
    env = dict(api=api, tok=Tokenizer(), mparts=parts, mprep=prepare,
               fit=lambda im, budget: im, pick=lambda out: out)
    for name in ('qwen_policy_job.py', 'qwen_context_job.py'):
        path = Path(__file__).with_name(name)
        exec(compile(path.read_text(), str(path), 'exec'), env)
    return env


class ContextOutputTests(unittest.TestCase):
    def test_done_keys_and_regular_actions(self):
        env = make_env(None)
        parse = env['_context_output']
        for raw, expected in (
                ('["done"]', 'DONE'),
                ('["wait"]', 'WAIT'),
                ('["launch","计算器"]', 'TAP:打开@计算器'),
                ('["tap",[123,456]]', 'TAP:坐标@123,456'),
                ('["keys","12+3="]', 'TAP:按键组@["1","2","+","3","="]'),
                ('["keys",["退格","按键 A"]]', 'TAP:按键组@["退格","按键 A"]')):
            with self.subTest(raw=raw):
                self.assertEqual(parse(raw), expected)
        for labels in (['长' * 32, '短'], ['x'] * 32, ['"', '按键@', '按键@']):
            wire = json.dumps(labels, ensure_ascii=False, separators=(',', ':'))
            action = parse(json.dumps(['keys', labels]))
            self.assertEqual(action, 'TAP:按键组@' + wire)
            self.assertEqual(env['_context_prior'](action), ['keys', labels])

    def test_keys_size_includes_the_serialized_command_and_prefix(self):
        parse = make_env(None)['_context_output']
        labels = ['A' * 32] * 28 + ['B' * 8]
        self.assertEqual(len(parse(json.dumps(['keys', labels]))), 1000)
        labels[-1] += 'B'
        self.assertEqual(parse(json.dumps(['keys', labels])), 'WAIT')

    def test_malformed_and_oversized_keys_do_not_produce_actions(self):
        parse = make_env(None)['_context_output']
        for value in ('', '1', '1' * 33, 'x\ny', [], ['x'], ['x', ''], ['a', 'b\t'],
                      ['x', 'a' * 33], ['A'] * 33, ['长' * 32] * 32, [1, 2],
                      ['x', False], ['x', ['a']], None):
            with self.subTest(value=value):
                self.assertEqual(parse(json.dumps(['keys', value])), 'WAIT')
        for raw in ('["keys",', '["keys","12",3]', '["done",1]', '["click","按键组@12"]'):
            self.assertEqual(parse(raw), 'WAIT')


class ContextTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.api = ScriptedAPI()
        env = make_env(self.api)
        home = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(home) / 'worker.sock'
        await self.enterAsyncContext(await env['continuous_bind'](path))
        self.client = ContextClient(path)

    async def start(self, goal='先点击下一页，再点击上海'):
        self.channel = await self.client.open(1, goal)
        self.addAsyncCleanup(self.disconnect)
        await self.frame(1, 1)

    async def disconnect(self):
        await self.channel.close()
        self.api.release.set()
        if self.api.blocks:
            await asyncio.wait_for(self.api.empty.wait(), 2)
            self.assertFalse(self.api.live)

    async def frame(self, frame_id, rev):
        image = Image.new('RGB', (64, 96), ((25, 215, 250)[frame_id - 1], 0, 0))
        await self.channel.send(dict(op='frame', frame_id=frame_id,
                                     version=frame_id, rev=rev), image)

    async def event(self, expected='candidate'):
        async with asyncio.timeout(2):
            while True:
                reply = await self.channel.recv()
                if reply['op'] in ('candidate', 'done'):
                    self.assertEqual(reply['op'], expected)
                    return reply

    async def test_next_action_reads_the_same_blocks_before_first_ack(self):
        await self.start()
        first = await self.event()
        self.assertEqual((first['action'], first['more']), ('TAP:下一页', True))
        await self.channel.send(dict(op='sent', seq=1, frame_id=1, sent_at=time.monotonic()))
        await asyncio.wait_for(self.api.draft.wait(), 2)
        await self.frame(2, 2)
        second = await self.event()
        self.assertEqual((second['action'], second['prev_seq'], second['more']), ('TAP:上海', 1, True))
        self.assertEqual(second['ctx'], first['ctx'])
        self.assertGreater(second['pre_ack_frames'], 0)
        self.assertGreater(second['pre_ack_tokens'], 0)
        self.assertEqual(second['pre_ack_candidates'], 1)
        self.assertEqual(len(self.api.blocks), 2)
        self.assertEqual({view for view, _, _ in self.api.steps}, {(0, 1)})
        self.assertEqual(self.api.steps[-1][1], (25, 215))
        self.assertIn('["click","下一页"]', Tokenizer.decode(self.api.blocks[1].token_ids))
        await self.channel.send(dict(op='ack', seq=1, applied=True))

    async def test_launch_then_keys_then_done_share_one_context(self):
        self.api.program = (['launch', '计算器'], ['keys', '12+3='], ['done'])
        await self.start('打开计算器并计算 12+3')
        ctx = None
        for seq, action in enumerate(('TAP:打开@计算器', 'TAP:按键组@["1","2","+","3","="]'), 1):
            step = await self.event()
            ctx = ctx or step['ctx']
            self.assertEqual((step['ctx'], step['action'], step['more']), (ctx, action, True))
            await self.channel.send(dict(op='sent', seq=seq, frame_id=step['frame_id'],
                                         sent_at=time.monotonic()))
            await self.channel.send(dict(op='ack', seq=seq, applied=True))
            await self.frame(seq+1, seq+1)
        done = await self.event('done')
        self.assertEqual((done['ctx'], done['prev_seq'], done['injections']), (ctx, 2, 3))
        self.assertEqual(len(self.api.blocks), 2)
        self.assertEqual({view for view, _, _ in self.api.steps}, {(0, 1)})
        self.assertEqual(self.api.steps[-1][1], (25, 215, 250))
        self.assertTrue(Tokenizer.decode(self.api.blocks[1].token_ids).endswith('["done"]'))

    async def test_rejected_transition_reopens_speculative_completion(self):
        self.api.program = (['launch', '工具'], ['done'], ['keys', '12'])
        await self.start('打开工具输入 12')
        first = await self.event()
        await self.channel.send(dict(op='sent', seq=1, frame_id=1, sent_at=time.monotonic()))
        await asyncio.wait_for(self.api.draft.wait(), 2)
        await self.frame(2, 2)
        async with asyncio.timeout(2):
            while not Tokenizer.decode(self.api.blocks[1].token_ids).endswith('["done"]'):
                await asyncio.sleep(.001)
        await self.frame(3, 3)
        await self.channel.send(dict(op='retry', seq=1))
        fresh = await self.event()
        self.assertEqual((fresh['epoch'],fresh['frame_id'],fresh['ctx']), (1,3,first['ctx']))
        self.assertIn('按键组',fresh['action'])
        self.assertEqual(len(self.api.blocks),2)

    async def test_visual_write_becomes_visible_within_one_action(self):
        self.api.release.clear()
        await self.start()
        await asyncio.wait_for(self.api.entered.wait(), 2)
        await self.frame(2, 1)
        self.api.release.set()
        reply = await self.event()
        self.assertGreater(reply['during_decode'], 0)
        # A new action prompt must not be needed to see the updated block.
        reads = []
        for _, frames, ids in self.api.steps:
            if len(ids) == 1:
                reads.append(frames)
            elif reads:
                break
        self.assertEqual((reads[0], reads[-1]), ((25,), (25, 215)))

    async def test_capacity_rollover_keeps_the_task_and_discards_the_old_image(self):
        await self.start()
        first = await self.event()
        old, transcript = self.api.blocks
        # Fit one image plus the worker's 256-token reserve but not both images.
        self.api.engine.max_seq_len = first['ctx_tokens'] + 256
        await self.channel.send(dict(op='stale', frame_id=first['frame_id']))
        await self.frame(2, 2)
        second = await self.event()
        self.assertEqual((second['action'], second['ctx']), ('TAP:上海', first['ctx']))
        self.assertEqual(second['context_rollovers'], 1)
        self.assertNotIn(old, self.api.live)
        self.assertIn(transcript, self.api.live)
        self.assertEqual(self.api.steps[-1][:2], ((2, 1), (215,)))

    async def test_eof_during_decode_releases_both_blocks(self):
        self.api.release.clear()
        await self.start()
        await asyncio.wait_for(self.api.entered.wait(), 2)
        self.assertEqual(len(self.api.live), 2)
        await self.channel.close()
        self.api.release.set()
        await asyncio.wait_for(self.api.empty.wait(), 2)
        self.assertFalse(self.api.live)
