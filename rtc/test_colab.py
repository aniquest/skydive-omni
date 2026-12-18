"""Exercise the Colab adapter with a local kernel stand-in and simulated signaling popup."""
import asyncio
import contextlib
import io
import json
from pathlib import Path
import queue
import sys
import threading
import types
import unittest
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
from aiohttp import web
from colab_signaling import Cloud, ORIGIN
from test_backend import Client

TEST_SDP = 'v=0\r\nm=audio 9 RTP/AVP 111\r\nm=video 9 RTP/AVP 96\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n'


class TestWorkerBridge(unittest.IsolatedAsyncioTestCase):
    """Only load the pipe functions and adapter. Never start the notebook worker."""

    def setUp(self):
        self.replies = queue.Queue()
        self.stdin = io.StringIO()
        fake = types.SimpleNamespace
        worker = fake(poll=lambda: None, stdin=self.stdin,
                      stdout=fake(readline=lambda: self.replies.get(timeout=3)))
        modules = {'google.colab': fake(output=None),
                   'IPython.display': fake(JSON=lambda data: fake(data=data), Javascript=str, display=None)}
        self.ns = dict(worker=worker, Backend=Mock())
        root = Path(__file__).parent
        with patch.dict(sys.modules, modules):
            for name, end in [('colab_worker.py', 'from pathlib import Path'), ('colab.py', 'class _RtcHost:')]:
                code, marker, _ = (root/name).read_text().partition(end)
                self.assertTrue(marker)
                exec(compile(code, name, 'exec'), self.ns)
        self.model = self.ns['Existing']()

    def reply(self, **row):
        self.replies.put('DIVE_REPLY ' + json.dumps(row) + '\n')

    async def test_action_and_new_frame_before_final_reply(self):
        self.assertTrue(self.model.streaming)
        self.assertTrue(self.model.batch_audio)
        event = dict(sid='a', seq=1, event='action', phase='ready', action='LEFT')
        self.replies.put('worker log\n')
        self.reply(**event)
        observed = asyncio.get_running_loop().create_future()
        def accept(row):
            observed.set_result((threading.get_ident(), row))
        turn = asyncio.create_task(self.model.ask('a', 1, jpeg='first', pcm='', on_event=accept))
        try:
            self.assertEqual(await asyncio.wait_for(observed, 1), (threading.get_ident(), event))
            await asyncio.wait_for(self.model.stage('a', 'next'), 1)
            await asyncio.wait_for(self.model.stage_audio('a', 2, 'AAE='), 1)
            self.assertFalse(turn.done())
            self.assertEqual([json.loads(s) for s in self.stdin.getvalue().splitlines()],
                             [dict(sid='a', seq=1, jpeg='first', pcm=''),
                              dict(kind='stage', sid='a', jpeg='next'),
                              dict(kind='audio', sid='a', seq=2, pcm='AAE=')])
        finally:
            self.reply(sid='a', seq=1, action='WAIT', ms=119)
        self.assertEqual((await turn)['ms'], 119)

    async def test_no_callback_drains_events(self):
        self.reply(sid='a', seq=1, event='action', action='LEFT', phase='ready')
        self.reply(sid='a', seq=1, action='WAIT', ms=120)
        self.assertEqual((await self.model.ask('a', 1))['ms'], 120)
        self.reply(sid='a', seq=-1)
        await self.model.ask('a', -1)

    async def test_reject_unmatched_event_before_callback(self):
        for sid, seq in [('other', 1), ('a', 2), ('a', True)]:
            model = self.ns['Existing']()
            callback = Mock()
            self.reply(sid=sid, seq=seq, event='action', action='LEFT', phase='ready')
            with self.assertRaises(ValueError):
                await model.ask('a', 1, on_event=callback)
            callback.assert_not_called()
            self.assertTrue(model.broken)


class TestCloud(unittest.IsolatedAsyncioTestCase):
    async def test_udp_forward_widget_is_distinct_and_local_only(self):
        cloud=Cloud(udp_forward=True)
        self.assertEqual(cloud.host,'127.0.0.1:42197')
        self.assertNotIn('42194',cloud.page)
        self.assertIn('加密 UDP 转发',cloud.page)
        req=types.SimpleNamespace(host=cloud.host,headers={'Origin':ORIGIN})
        with self.assertRaises(web.HTTPForbidden):
            await cloud._connect(req)
        resp=await cloud._page(req)
        self.assertIn('ws://127.0.0.1:42197',resp.headers['Content-Security-Policy'])
        self.assertNotIn(cloud.code,resp.text)
        req.host='127.0.0.1:42194'
        with self.assertRaises(web.HTTPForbidden):
            await cloud._page(req)

    async def asyncSetUp(self):
        self.enterContext(patch('aioice.ice.get_host_addresses',return_value=['127.0.0.1']))
        # Keep the actual deployment port free throughout this test.
        original = web.TCPSite
        self.cloud = Cloud()
        self.addAsyncCleanup(self.cloud.close)
        with patch('colab_signaling.web.TCPSite',lambda runner,host,port: original(runner,host,0)):
            with contextlib.redirect_stdout(io.StringIO()):
                await self.cloud.start()
        port = self.cloud.runner.addresses[0][1]
        self.url = f'http://127.0.0.1:{port}'
        self.session = aiohttp.ClientSession(headers={'Host':'127.0.0.1:42194'})
        self.addAsyncCleanup(self.session.close)

    async def connect(self):
        ws=await self.session.ws_connect(self.url+'/dive',origin=ORIGIN)
        self.addAsyncCleanup(ws.close)
        await ws.send_json({'type':'pair','code':self.cloud.code})
        self.assertEqual(await ws.receive_json(),{'type':'paired'})
        self.assertTrue(self.cloud.ready.is_set())
        return ws

    async def test_pair_and_filter(self):
        async with self.session.get(self.url+'/') as resp:
            self.assertEqual(resp.status,200)
            self.assertNotIn(self.cloud.code,await resp.text())
        with self.assertRaises(aiohttp.WSServerHandshakeError):
            await self.session.ws_connect(self.url+'/dive',origin='http://example.invalid')
        async with self.session.ws_connect(self.url+'/dive',origin=ORIGIN) as bad:
            await bad.send_json({'type':'pair','code':'invalid'})
            self.assertEqual((await bad.receive()).type,aiohttp.WSMsgType.CLOSE)
        ws=await self.connect()
        with self.assertRaises(ValueError):
            await self.cloud.answer('print(42)')
        request=asyncio.create_task(self.cloud.answer(TEST_SDP))
        offer=await ws.receive_json()
        self.assertEqual(set(offer),{'type','id','sdp'})
        await ws.send_json({'type':'answer','id':'stale','sdp':TEST_SDP})
        await ws.send_json({'type':'answer','id':offer['id'],'sdp':TEST_SDP,'code':'irrelevant'})
        with self.assertRaises(ValueError):
            await asyncio.wait_for(request,2)
        request=asyncio.create_task(self.cloud.answer(TEST_SDP))
        await ws.receive_json()
        await ws.close()
        with self.assertRaises(ConnectionError):
            await asyncio.wait_for(request,2)

    async def test_forward_callback_limits_stun_override_to_its_own_answer(self):
        fake=types.SimpleNamespace
        modules={'google.colab':fake(output=fake(register_callback=lambda *args:None)),
                 'IPython.display':fake(JSON=dict,Javascript=str,display=lambda value:None)}
        backend=fake(stun='stun:example.invalid',answer=AsyncMock(side_effect=ValueError('bad offer')))
        namespace=dict(_rtc_host=fake(backend=backend))
        code=Path(__file__).with_name('forward_colab.py').read_text()
        with patch.dict(sys.modules,modules):
            exec(compile(code,'forward_colab.py','exec'),namespace)
        socket=Mock()
        socket.get_extra_info.return_value=('local.invalid',1234)
        loop=asyncio.get_running_loop()
        with patch.object(loop,'create_datagram_endpoint',new=AsyncMock(return_value=(socket,Mock()))), \
                patch.dict(namespace,{'_forward_sdp':lambda offer,addr:offer}):
            with self.assertRaises(ValueError):
                await namespace['_rtc_forward'].begin('test','offer')
        backend.answer.assert_awaited_once_with('offer',use_stun=False)
        self.assertEqual(backend.stun,'stun:example.invalid')
        socket.close.assert_called_once()

    async def test_signal_only_local_colab(self):
        callbacks={}
        calls=[]
        class JSON:
            def __init__(self,data):
                self.data=data
        def turn(packet,on_event=None):
            seq=packet['seq']
            calls.append(seq)
            row=dict(sid=packet['sid'],seq=seq)
            if seq==0:
                row.update(ready=True,step=packet['step'])
            elif seq>0:
                assert set(packet)=={'sid','seq','jpeg','pcm','rev','feedback'}
                assert callable(on_event)
                row.update(action='LEFT',ms=1)
            return JSON(row)
        fake = types.SimpleNamespace
        modules={'google.colab':fake(output=fake(register_callback=callbacks.__setitem__)),
                 'IPython.display':fake(JSON=JSON,Javascript=str,display=lambda value:None)}
        namespace=dict(turn=turn,stage_frame=Mock(),write_packet=Mock(),worker=fake(poll=lambda:None))
        root=Path(__file__).parent
        code='\n'.join((root/name).read_text() for name in ('backend.py','colab.py'))
        with patch.dict(sys.modules,modules):
            exec(compile(code,'dive_colab.py','exec'),namespace)
        self.addCleanup(namespace['rtc_close'])
        namespace['b'].stun=None
        self.assertEqual(len(callbacks),1)
        callback=next(iter(callbacks.values()))
        self.assertEqual(callback('invalid').data,{'type':'error'})
        ws=await self.connect()
        async def relay():
            pkt=await ws.receive_json()
            self.assertEqual(set(pkt),{'id','type','sdp'})
            self.assertEqual(pkt['type'],'offer')
            reply=(await asyncio.to_thread(callback,pkt['sdp'])).data
            self.assertEqual(set(reply),{'type','sdp'})
            await ws.send_json(dict(reply,id=pkt['id']))
        forwarding=asyncio.create_task(relay())
        peer=Client(fake(answer=self.cloud.answer,step=400),'board')
        self.addAsyncCleanup(peer.close)
        await asyncio.wait_for(peer.open(),7)
        await forwarding
        # The control relay can vanish after signaling. Media and actions still flow.
        await ws.close()
        # The protocol must deliver consecutive actions without speech gating.
        for seq in (1,2):
            row=await peer.read()
            self.assertEqual((row['seq'],row['action']),(seq,'LEFT'))
        stats=namespace['rtc_stats']()
        self.assertGreaterEqual(stats['calls'],2)
        self.assertGreaterEqual(stats['audio_staged'],1)
        self.assertEqual(stats['audio_stage_errors'],0)
        self.assertGreaterEqual(stats['actions'],2)
        self.assertEqual(stats['model_ms'],1)
        await peer.close()
        await asyncio.sleep(.2)
        self.assertEqual(calls[0],0)
        self.assertEqual(calls[-1],-1)


if __name__=='__main__':
    unittest.main()
