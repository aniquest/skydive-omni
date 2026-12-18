"""Load only pure events, text and scheduling logic, without importing the GPU worker."""
import ast
from pathlib import Path
import re
from types import SimpleNamespace
import unittest


def load_events():
    path=Path(__file__).resolve().parents[1]/'mini'/'gpu.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    names={'LiveAction','should_yield','ScreenOutput','screen_action','parse','location'}
    tree.body=[n for n in tree.body if getattr(n,'name',None) in names]
    scope={'re':re}
    exec(compile(tree,str(path),'exec'),scope)
    return SimpleNamespace(**{k:scope[k] for k in names})


api=load_events()


class TestActionEvents(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        decoder=SimpleNamespace(decode=lambda ids,**kwargs:''.join(map(chr,ids)))
        self.duplex=SimpleNamespace(current_turn_ended=True, tokenizer=decoder, screen_output=api.ScreenOutput(),
            chunk_terminator_token_ids={-2},turn_terminator_token_ids={-3},unit_end=-4,
            chunk_speak_token_ids={-1},tts_bos_token_id=-5,tts_eos_token_id=-6,
            grammar=[(word,list(map(ord,word))) for word in ('TAP:','WAIT','STOP')])
        self.action=api.LiveAction(self.duplex,'screen',self.rows.append,1)

    def push(self,text):
        for c in text:self.action.token(ord(c))

    def test_newline_before_turn_end_and_no_final_duplicate(self):
        self.action.token(-1)
        self.push("TAP:坐标@375,4")
        self.assertEqual(self.rows,[])
        self.push("21\n")
        self.assertEqual(self.rows,['TAP:坐标@375,421'])
        self.action.token(-3)
        self.action.token(-4)
        final=self.duplex.screen_output.push(dict(is_listen=False,end_of_turn=True,text='TAP:坐标@375,421'))
        self.assertEqual((self.rows,final),(['TAP:坐标@375,421'],'WAIT'))

    def test_continuation_after_new_audio(self):
        self.action.token(-1)
        self.push('TAP:搜索')
        self.assertFalse(api.should_yield(self.action,1))
        self.assertTrue(api.should_yield(self.action,2))
        self.action.token(-2)
        self.action.token(-4)
        self.assertEqual(self.rows,[])
        self.duplex.screen_output.push(dict(is_listen=False,end_of_turn=False,text="TAP:搜索"))
        self.duplex.current_turn_ended=False
        self.action=api.LiveAction(self.duplex,'screen',self.rows.append,2)
        self.action.token(-1)
        self.assertIsNone(self.action.allowed())
        self.push('历史')
        self.action.token(-3)
        self.assertEqual(self.rows,['TAP:搜索历史'])

    def test_verb_grammar_only_after_speak(self):
        self.assertIsNone(self.action.allowed())
        self.action.token(-1)
        self.assertEqual(self.action.allowed(),sorted(map(ord,'TWS')))
        self.push('TA')
        self.assertEqual(self.action.allowed(),[ord('P')])
        self.push('P:')
        self.assertIsNone(self.action.allowed())
        self.push('输入@Hello there')
        self.assertEqual(self.rows,[])
        self.action.token(-3)
        self.assertEqual(self.rows,['TAP:输入@Hello there'])

    def test_closed_board_command(self):
        self.action=api.LiveAction(self.duplex,'board',self.rows.append,1)
        self.action.token(-1)
        self.push('LEF')
        self.assertEqual(self.rows,[])
        self.push('T')
        self.assertEqual(self.rows,['LEFT'])
        self.action.token(-3)
        self.assertEqual(self.rows,['LEFT'])

    def test_no_partial_out_of_bounds(self):
        self.push('TAP:坐标@125,1024\n')
        self.action.token(-3)
        self.assertEqual(self.rows,[])

    def test_marks_are_fixed_and_unique(self):
        self.assertEqual({api.location(i) for i in range(36)},
                         {(x,y) for x in range(100,901,160) for y in range(100,901,160)})

