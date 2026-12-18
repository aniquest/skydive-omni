"""Direct HTTPS and WebRTC loopback with artificial media only. Never import the model."""
import asyncio
import contextlib
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import aiohttp
from backend import Backend
from server import serve
from test_backend import Client


class Synthetic:
    broken = False

    async def start(self):
        pass

    async def ask(self, sid, seq, **fields):
        if seq == 0:
            return dict(ready=True, step=400)
        if seq > 0:
            assert fields['pcm'] and fields['jpeg']
            return dict(action='TAP:测试', phase='decoding')
        return {}

    async def close(self):
        pass


class DirectLink(unittest.IsolatedAsyncioTestCase):
    async def test_pairing_pin_and_synthetic_round_trip(self):
        address = '127.0.0.1'
        self.enterContext(patch('aioice.ice.get_host_addresses', return_value=[address]))
        self.enterContext(patch.object(asyncio.get_running_loop(), 'add_signal_handler'))
        with socket.socket() as tmp:
            tmp.bind((address, 0))
            port = tmp.getsockname()[1]
        folder = self.enterContext(tempfile.TemporaryDirectory())
        code = Path(folder) / 'test.pin'
        args = SimpleNamespace(host=address, port=port, pair_file=str(code), phone=address, minutes=1)
        backend = Backend(Synthetic())
        runner = asyncio.create_task(serve(args, backend, 'd'))
        try:
            async with asyncio.timeout(6):
                while not code.exists() and not runner.done():
                    await asyncio.sleep(.01)
            if runner.done():
                await runner
            host, port, fingerprint, token, mode, _ = code.read_text().split(':')
            self.assertEqual((mode, host), ('d', address))
            url = f'https://{host}:{port}/v1/offer'
            pin = aiohttp.Fingerprint(bytes.fromhex(fingerprint))
            async with aiohttp.ClientSession() as http:
                async with http.post(url, ssl=pin) as rejected:
                    self.assertEqual(rejected.status, 403)
                async def answer(sdp):
                    async with http.post(url, data=sdp.encode('ascii'), ssl=pin,
                                         headers={'Authorization':'Bearer '+token}) as response:
                        self.assertEqual(response.status, 200)
                        body = await response.text()
                        self.assertNotIn(' typ relay', body)
                        return body
                phone = Client(SimpleNamespace(answer=answer, step=400), 'screen')
                try:
                    await phone.open()
                    row = await phone.read()
                    self.assertEqual(row['action'], 'TAP:测试')
                    self.assertGreater(row['video'], 0)
                    self.assertGreaterEqual(row['audio'], 400)
                finally:
                    await phone.close()
        finally:
            runner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner
        self.assertFalse(code.exists())
