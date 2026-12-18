"""No model or device. Validate only the generated protocol and Colab IPC."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from qwen_client import QwenClient
from qwen_policy_job import _dive_output
from qwen_worker_job import dive_start


class PolicyTests(unittest.IsolatedAsyncioTestCase):
    def test_generated_tools(self):
        for call, expected in [
            (['launch', '另一款应用'], 'TAP:打开@另一款应用'),
            (['click', '第三个标签'], 'TAP:第三个标签'),
            (['click', 'visible text[下载]'], 'TAP:下载'),
            (['type', 'visible text[保存]'], 'TAP:输入@visible text[保存]'),
            (['click', 8], 'TAP:8'),
            (['click', '500, 801'], 'TAP:坐标@500,801'),
            (['click', [540, 293]], 'TAP:坐标@540,293'),
            (['click', '第 1,2 项'], 'TAP:第 1,2 项'),
            (['type', '500, 801'], 'TAP:输入@500, 801'),
            (['type', '输入文本，打开下一页'], 'TAP:输入@输入文本，打开下一页'),
            (['tap', [4, 208]], 'TAP:坐标@4,208'),
            (['long', [10, 1000]], 'TAP:长按@10,1000'),
            (['double', [11, 896]], 'TAP:双击@11,896'),
            (['swipe', '[17, 625, 22, 133]'], 'TAP:滑动@17,625,22,133'),
            (['enter'], 'TAP:回车'), (['back', ''], 'TAP:返回'),
            (['scroll_up'], 'TAP:向上滚动'), (['scroll_down'], 'TAP:向下滚动'),
            (['recents'], 'TAP:最近任务'), (['home'], 'TAP:桌面'),
            (['stop'], 'STOP'), (['wait'], 'WAIT')]:
            self.assertEqual(_dive_output(json.dumps(call)), expected)

    def test_incomplete_or_ambiguous_output(self):
        for raw in ('', '[]', '["tap",[-1,100]]', '["launch",""]', '["long",[1]]',
                    '["click","打开@other"]', '["click","输入@a"]', '["tap",[true,1]]',
                    '["launch","abc"', '["swipe",[1,2,3,1001]]', '["type","a\\nb"]',
                    '["home","a"]', '["click","a","b"]', '["unknown",2]', '["click","2,1001"]'):
            self.assertEqual(_dive_output(raw), 'WAIT')

    async def test_full_resolution_and_previous_actions(self):
        async def decide(im, instruction, history):
            self.assertEqual(im.size, (432, 960))
            self.assertEqual(instruction, '任意意图')
            self.assertEqual(history, ['TAP:打开@示例'])
            return 'TAP:选项', True
        with tempfile.TemporaryDirectory(dir='/tmp') as home:
            path = Path(home) / 'test.sock'
            async with await dive_start(path, None, decide=decide):
                c = QwenClient(path)
                answer = await c.decide(Image.new('RGB', (432,960)), '任意意图', ['TAP:打开@示例'])
                self.assertEqual(answer, ('TAP:选项', True))
