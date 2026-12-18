"""Exercise only the worker's pure text functions. Never import the GPU module."""
import ast
from pathlib import Path
import re
import unittest
from unittest.mock import Mock


def text_functions():
    path = Path(__file__).resolve().parents[1] / 'mini' / 'gpu.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = {'parse', 'ScreenOutput', 'screen_action', 'next_action'}
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    scope = {'re': re}
    exec(compile(tree, str(path), 'exec'), scope)
    return scope['ScreenOutput'], scope['next_action']


ScreenOutput, next_action = text_functions()


def part(text='', final=True, listening=False):
    return dict(text=text, is_listen=listening, end_of_turn=final)


def generate(*answers, mode='screen'):
    duplex = Mock()
    if mode == 'screen':
        duplex.screen_output = ScreenOutput()
    duplex.streaming_generate.side_effect = answers
    return [next_action(duplex, mode) for _ in answers]


class TestScreenOutput(unittest.TestCase):
    def test_prefix_is_also_a_valid_label(self):
        results = generate(part('TA', False), part('P:搜索', False), part('历史', False),
                           part(), part(), part('TAP:主页'))
        self.assertEqual(results, ['WAIT', 'WAIT', 'WAIT', 'TAP:搜索历史', 'WAIT', 'TAP:主页'])

    def test_interrupted_or_new_session(self):
        self.assertEqual(generate(part('TAP:', False), part('', False, True), part('索'),
                                  part('TAP:', False), part('', True, True), part('确认')),
                         ['WAIT'] * 6)
        self.assertEqual(generate(part('TAP:搜', False)), ['WAIT'])
        self.assertEqual(generate(part('索'), part('TAP:更多')), ['WAIT', 'TAP:更多'])

    def test_scroll_and_stop(self):
        self.assertEqual(generate(part('TAP:向', False), part('下滚动。'), part('向上滚动'),
                                  part('SCROLL_DOWN'), part('scroll up'), part('ST', False),
                                  part('OP'), part('停止'), part('WAIT')),
                         ['WAIT', 'TAP:向下滚动', 'TAP:向上滚动', 'TAP:向下滚动', 'TAP:向上滚动',
                          'WAIT', 'STOP', 'STOP', 'WAIT'])

    def test_numeric_labels(self):
        for i, digit in enumerate('零一二三四五六七八九'):
            with self.subTest(digit=digit):
                self.assertEqual(generate(part('TAP： ' + digit), part(digit)), ['TAP:' + str(i)] * 2)
        self.assertEqual(generate(part('TAP:两'), part('TAP:十'), part('TAP:二十', False),
                                  part('三'), part('TAP:〇７'), part('TAP:一键搜索'), part('TAP:第二页')),
                         ['TAP:2', 'TAP:10', 'WAIT', 'TAP:23', 'TAP:07', 'TAP:一键搜索', 'TAP:第二页'])

    def test_bad_turn_cannot_leak_a_suffix_or_extra_action(self):
        self.assertEqual(generate(part('x' * 1051, False), part('TAP:返回'), part('TAP:主页')),
                         ['WAIT', 'WAIT', 'TAP:主页'])
        for s in ('TAP:', 'TAP:搜索\nTAP:确认', 'TAP:搜索 TAP:确认', 'TAP:搜\x00索',
                  'TAP:搜\u2028索', 'TAP:搜\ufffd索', 'TAP:' + '测'*1001, 'TAP:WAIT'):
            with self.subTest(text=s):
                self.assertEqual(generate(part(s)), ['WAIT'])

    def test_listen_flushes_once_and_resets(self):
        self.assertEqual(generate(part('TAP:搜',False),part('索',False),part('',False,True),
                                  part('',False,True),part('TAP:首页',False),part('',True,True)),
                         ['WAIT','WAIT','TAP:搜索','WAIT','WAIT','WAIT'])
        self.assertEqual(generate(part('向下滚动',False),part(),part('点击视频'),part('stop',False)),
                         ['TAP:向下滚动','WAIT','TAP:视频','STOP'])

    def test_text_is_hidden_by_listen_in_the_same_unit(self):
        duplex = Mock()
        duplex.screen_output = ScreenOutput()
        duplex.total_ids = [123, 124, 9, 10, 11, 12, 13]
        duplex.turn_eos_token_id, duplex.listen_token_id = 11, 12
        duplex.streaming_generate.side_effect = [
            part('TAP:搜', False), dict(part('', False, True), n_tokens=2), part('', False, True)]
        duplex.tokenizer.decode.return_value = '索'
        self.assertEqual([next_action(duplex, 'screen') for _ in range(3)],
                         ['WAIT', 'TAP:搜索', 'WAIT'])
        duplex.tokenizer.decode.assert_called_once_with([10, 11], skip_special_tokens=True)

    def test_same_unit_board_answer_is_not_lost_or_repeated(self):
        duplex = Mock()
        duplex.total_ids = [123, 124, 9, 10, 11, 12, 13]
        duplex.turn_eos_token_id, duplex.listen_token_id = 11, 12
        duplex.streaming_generate.side_effect = [
            dict(part('', False, True), n_tokens=2), part('', False, True)]
        duplex.tokenizer.decode.return_value = 'RIGHT'
        self.assertEqual(next_action(duplex, 'board'), 'RIGHT')
        self.assertEqual(duplex.phase, 'decoding')
        self.assertEqual(next_action(duplex, 'board'), 'WAIT')
        duplex.tokenizer.decode.assert_called_once_with([10, 11], skip_special_tokens=True)

    def test_actions(self):
        cases={
            '请点搜索':'搜索','click on “Search”':'Search','TAP:七':'7',
            'go back':'返回','返回上一级':'返回','go home':'桌面',
            '回到桌面':'桌面','recent apps':'最近任务','多任务':'最近任务',
            'TAP:打开@计算器':'打开@计算器','open Google Maps':'打开@Google Maps',
            '输入杭州天气':'输入@杭州天气','type Hello there':'输入@Hello there',
            'TAP:输入@返回桌面！':'输入@返回桌面！','enter':'回车','按一下回车':'回车',
            'tap(123, 456)':'坐标@123,456','TAP:坐标@0,1000':'坐标@0,1000',
            '长按@12,34':'长按@12,34','double tap (1,2)':'双击@1,2',
            'TAP:滑动@1,2,3,4':'滑动@1,2,3,4','swipe 0,1000,50,20,350':'滑动@0,1000,50,20,350',
            'TAP:输入@'+'字'*997:'输入@'+'字'*997
        }
        for text, action in cases.items():
            with self.subTest(text=text[:60]):
                self.assertEqual(generate(part(text)),['TAP:'+action])
        for text in ('TAP:坐标@1001,5','TAP:双击@-3,6','TAP:长按@3','TAP:滑动@1,2,3,4,0',
                     'TAP:输入@'+'字'*998,'TAP:打开@','TAP:输入@','TAP:坐标@1,2,3'):
            with self.subTest(text=text[:60]):
                self.assertEqual(generate(part(text)),['WAIT'])

    def test_multi_step_uses_new_model_decisions(self):
        self.assertEqual(generate(part('打开计算器'),part('点击七'),part('TAP:坐标@5',False),
                                  part('00,50'),part('返回'),part('回车')),
                         ['TAP:打开@计算器','TAP:7','WAIT','TAP:坐标@500,50','TAP:返回','TAP:回车'])

    def test_board_still_uses_each_chunk(self):
        self.assertEqual(generate(part('LEFT', False), part('右边'), part('LEFT', True, True),
                                  part('TAP:向下滚动'), part('停止'), mode='board'),
                         ['LEFT', 'RIGHT', 'WAIT', 'WAIT', 'STOP'])


if __name__ == '__main__':
    unittest.main()
