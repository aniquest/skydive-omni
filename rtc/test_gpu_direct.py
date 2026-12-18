"""No GPU, network, files, subprocesses or model imports."""
import asyncio
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import gpu_direct as direct


class DirectTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.args = SimpleNamespace(remote_linux_gpu=True, host='remote.invalid', minutes=30, port=42204)
        self.spawn = self.enterContext(patch.object(asyncio, 'create_subprocess_exec', new_callable=AsyncMock))
        self.serve = self.enterContext(patch.object(direct, 'serve', new_callable=AsyncMock))

    async def test_requires_explicit_linux_instance(self):
        with patch.object(direct.sys, 'platform', 'darwin'), self.assertRaises(RuntimeError):
            await direct.main(self.args)
        self.args.remote_linux_gpu = False
        with self.assertRaises(ValueError):
            await direct.main(self.args)
        self.serve.assert_not_awaited()
        self.spawn.assert_not_awaited()

    async def test_rejects_private_or_unassigned_addresses_and_missing_snapshot(self):
        with patch.object(direct.sys, 'platform', 'linux'), \
                patch.object(direct.aioice.ice, 'get_host_addresses', return_value=[]) as hosts, \
                patch.object(direct, 'WEIGHTS') as weights:
            with self.assertRaises(ValueError):
                direct.check_target('localhost')
            with self.assertRaises(ValueError):
                direct.check_target(str(direct.ipaddress.IPv4Address(0)))
            hosts.assert_not_called()
            # Synthetic unicast IPv4 used only in the in-memory interface list.
            public = str(direct.ipaddress.IPv4Address(0x01020304))
            with self.assertRaises(ValueError):
                direct.check_target(public)
            hosts.return_value = [public]
            weights.glob.return_value = []
            with self.assertRaises(RuntimeError):
                direct.check_target(public)
            weights.glob.return_value = [object()]
            direct.check_target(public)
        self.spawn.assert_not_awaited()

    async def test_route_and_ice_binding(self):
        original = direct.aioice.ice.get_host_addresses
        async def inspect(args, service, kind):
            self.assertEqual(kind, 'd')
            self.assertIsInstance(service.model, direct.GpuWorker)
            self.assertIsNone(service.stun)
            self.assertEqual(service.step, 400)
            self.assertEqual(direct.aioice.ice.get_host_addresses(True, True), [args.host])
            self.assertEqual(direct.aioice.ice.get_host_addresses(False, True), [])
        self.serve.side_effect = inspect
        with patch.object(direct, 'check_target') as check:
            await direct.main(self.args)
            check.assert_called_once_with(self.args.host)
        self.serve.assert_awaited_once()
        self.assertIs(original, direct.aioice.ice.get_host_addresses)
        self.spawn.assert_not_awaited()

    async def test_worker_protocol_and_offline_launch(self):
        worker = direct.GpuWorker()
        p = Mock(returncode=None)
        p.wait = AsyncMock()
        p.stdin.drain = AsyncMock()
        p.stdout = asyncio.StreamReader()
        p.stdout.feed_data(b'initializing\n')
        for reply in (dict(model='fake',gpu='fake'), dict(sid='a',seq=0,ready=True,step=400),
                      dict(sid='a',seq=1,action='WAIT'), dict(sid='other',seq=2)):
            p.stdout.feed_data(b'DIVE_REPLY '+json.dumps(reply).encode()+b'\n')
        p.stdout.feed_eof()
        self.spawn.return_value = p
        await worker.start()
        self.addAsyncCleanup(worker.close)
        launch = self.spawn.await_args
        self.assertEqual(launch.args[-1], str(direct.WORKER))
        for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'):
            self.assertEqual(launch.kwargs['env'][name], '1')
        self.assertTrue((await worker.ask('a', 0, mode='board', step=400))['ready'])
        self.assertEqual((await worker.ask('a', 1, pcm='', jpeg=''))['action'], 'WAIT')
        self.assertEqual(json.loads(p.stdin.write.call_args.args[0]),dict(sid='a',seq=1,pcm='',jpeg=''))
        with self.assertRaises(ValueError):
            await worker.ask('a', 2)
        self.assertTrue(worker.broken)
        with self.assertRaises(RuntimeError):
            await worker.ask('a', 3)
        await worker.close()
        p.terminate.assert_called_once()
        p.wait.assert_awaited_once()

    async def test_stage_and_event_during_inference(self):
        worker = direct.GpuWorker()
        self.assertTrue(worker.streaming)
        self.assertTrue(worker.batch_audio)
        p = worker.process = Mock(returncode=None)
        p.stdin.drain = AsyncMock()
        p.stdout = asyncio.StreamReader()
        def reply(row):
            p.stdout.feed_data(b'DIVE_REPLY ' + json.dumps(row).encode() + b'\n')
        event = dict(sid='a', seq=7, event='action', phase='ready', action='LEFT')
        observed = asyncio.get_running_loop().create_future()
        turn = asyncio.create_task(worker.ask('a', 7, jpeg='first', on_event=observed.set_result))
        reply(event)
        self.assertEqual(await asyncio.wait_for(observed, 1), event)
        await asyncio.wait_for(worker.stage('a', 'next'), 1)
        await asyncio.wait_for(worker.stage_audio('a', 8, 'AAE='), 1)
        self.assertFalse(turn.done())
        self.assertEqual([json.loads(call.args[0]) for call in p.stdin.write.call_args_list],
                         [dict(sid='a', seq=7, jpeg='first'), dict(kind='stage', sid='a', jpeg='next'),
                          dict(kind='audio', sid='a', seq=8, pcm='AAE=')])
        reply(dict(sid='a', seq=7, action='WAIT', ms=121))
        self.assertEqual((await turn)['ms'], 121)
        reply(dict(event, seq=8))
        reply(dict(sid='a', seq=8, action='WAIT', ms=122))
        self.assertEqual((await worker.ask('a', 8))['ms'], 122)

    async def test_no_callback_for_mismatched_stream_event(self):
        worker = direct.GpuWorker()
        p = worker.process = Mock(returncode=None)
        p.stdin.drain = AsyncMock()
        p.stdout = asyncio.StreamReader()
        event = dict(sid='other', seq=1, event='action', phase='ready', action='LEFT')
        p.stdout.feed_data(b'DIVE_REPLY ' + json.dumps(event).encode() + b'\n')
        callback = Mock()
        with self.assertRaises(ValueError):
            await worker.ask('a', 1, on_event=callback)
        callback.assert_not_called()
        self.assertTrue(worker.broken)


if __name__ == '__main__':
    unittest.main()
