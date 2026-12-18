"""Offline only. Unix sockets, 127.0.0.1, synthetic pixels and scripted tokens."""
import asyncio
import contextlib
import json
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import aiohttp
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

import qwen_direct as direct
from test_qwen_context_job import ScriptedAPI, make_env
from test_qwen_text import SyntheticScreen


LOCAL = '127.0.0.1'


def free_port(kind):
    with socket.socket(socket.AF_INET, kind) as sock:
        sock.bind((LOCAL, 0))
        return sock.getsockname()[1]


class DirectTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = direct.parse_args([
            '--remote-linux-gpu', '--host', LOCAL, '--phone', LOCAL,
            '--pair-file', str(home / 'test.pair'), '--context-socket', str(home / 'worker.sock')])
        self.api = ScriptedAPI()
        worker = make_env(self.api)
        await self.enterAsyncContext(await worker['continuous_bind'](self.args.context_socket))
        self.enterContext(patch.object(direct.ice, 'get_host_addresses', return_value=[LOCAL]))

    def test_only_explicit_interface_and_private_worker(self):
        args = self.args
        self.assertEqual((args.port, args.udp_port, args.phone_udp), (42204, 42205, args.phone))
        # Synthetic public IPs are passed only to the argument validator.
        args.host, args.bind = '1.2.3.4', '10.1.2.3'
        args.phone, args.phone_udp = '1.2.3.5', '1.2.3.6'
        with patch.object(direct.sys, 'platform', 'linux'):
            with self.assertRaises(ValueError):
                direct.check_target(args)
            direct.ice.get_host_addresses.return_value = [args.bind]
            direct.check_target(args)
            for name, value in (('host', '10.2.3.4'), ('phone_udp', LOCAL), ('minutes', 121),
                                ('port', 0), ('udp_port', 65536)):
                with self.subTest(name=name), patch.object(args, name, value), self.assertRaises(ValueError):
                    direct.check_target(args)
            args.context_socket.chmod(0o666)
            with self.assertRaises(ValueError):
                direct.check_target(args)
        with patch.object(direct.sys, 'platform', 'darwin'), self.assertRaises(RuntimeError):
            direct.check_target(args)

    def test_candidates_and_udp_datagrams_are_phone_scoped(self):
        line = 'a=candidate:1 1 UDP 100 127.0.0.1 48001 typ host'
        offer = '\r\n'.join([line, line.replace(LOCAL, '10.0.0.1'), line.replace(LOCAL, 'x.local'),
                             line.replace('UDP', 'tcp'), 'a=end-of-candidates'])
        self.assertEqual(direct.direct_offer(offer, LOCAL), line+'\r\n')
        for candidate in [line.replace('host', 'ReLaY'), line+' typ relay', line.replace('48001', '0')]:
            with self.assertRaises(ValueError):
                direct.direct_offer(candidate, LOCAL)

    async def test_stale_socket_does_not_publish_a_pairing_code(self):
        self.args.context_socket = self.args.context_socket.with_name('stale.sock')
        self.args.port = free_port(socket.SOCK_STREAM)
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(str(self.args.context_socket))
        with patch.object(direct, 'check_target'), self.assertRaises(OSError):
            await direct.main(self.args)
        self.assertFalse(self.args.pair_file.exists())

    async def test_udp_source_and_selected_pair_verification(self):
        protocol = direct._PhoneProtocol(None, self.args)
        with patch.object(direct.ice.StunProtocol, 'datagram_received') as receive:
            protocol.datagram_received(b'test', ('127.0.0.2', 45000))
            receive.assert_not_called()
            protocol.datagram_received(b'test', (LOCAL, 45000))
            receive.assert_called_once()
        service = direct.DirectBackend(self.args)
        pair = SimpleNamespace(selected=True, state='succeeded', local_candidate=protocol.local_candidate,
                               remote_candidate=SimpleNamespace(type='relay', host=LOCAL, transport='udp'))
        session = SimpleNamespace(pc=SimpleNamespace(iceConnectionState='completed'),
                                  direct_ice=SimpleNamespace(get_statistics=lambda: [pair]))
        self.assertIsNone(service.selected_pair(session))
        pair.remote_candidate.type = 'prflx'
        self.assertIs(service.selected_pair(session), pair)
        pair.selected = False
        self.assertIsNone(service.selected_pair(session))

    async def phone(self):
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(peer.close)
        peer.addTransceiver('audio', direction='sendonly')
        video = peer.addTransceiver('video', direction='sendonly')
        channel = peer.createDataChannel('dive', ordered=True)
        await peer.setLocalDescription(await peer.createOffer())
        return peer, video, channel

    async def test_no_ephemeral_fallback_if_port_busy(self):
        service = direct.DirectBackend(self.args)
        await service.start()
        self.addAsyncCleanup(service.close)
        peer, _, _ = await self.phone()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reserved:
            reserved.bind((LOCAL, 0))
            self.args.udp_port = reserved.getsockname()[1]
            with self.assertRaises(OSError):
                await service.answer(peer.localDescription.sdp)
        self.assertFalse(service.stats()['direct_verified'])

    async def test_private_bind_public_pin_and_mapped_sdp(self):
        # A distinct loopback address stands in for the mapped public address.
        # No packets are sent to that address and no cloud NAT is assumed.
        args = self.args
        args.host = '127.0.0.2'
        args.port = free_port(socket.SOCK_STREAM)
        args.udp_port = free_port(socket.SOCK_DGRAM)
        self.enterContext(patch.object(asyncio.get_running_loop(), 'add_signal_handler'))
        self.enterContext(patch.object(direct, 'check_target'))
        peer, _, channel = await self.phone()
        original = direct.server.web
        runner = asyncio.create_task(direct.main(args))
        try:
            async with asyncio.timeout(5):
                while not args.pair_file.exists() and not runner.done():
                    await asyncio.sleep(.01)
                if runner.done():
                    await runner
                host, port, fingerprint, token, mode, _ = args.pair_file.read_text().split(':')
                self.assertEqual((host, mode), (args.host, 'd'))
                self.assertEqual(args.pair_file.stat().st_mode & 0o777, 0o600)
                pin = aiohttp.Fingerprint(bytes.fromhex(fingerprint))
                url = f'https://{LOCAL}:{port}/v1/offer'
                async with aiohttp.ClientSession() as http:
                    async with http.post(url, ssl=pin) as rejected:
                        self.assertEqual(rejected.status, 403)
                    async with http.post(url, ssl=pin, data=peer.localDescription.sdp.encode(),
                                         headers={'Authorization': 'Bearer '+token}) as reply:
                        self.assertEqual(reply.status, 200)
                        answer = await reply.text()
                self.assertNotIn(LOCAL, answer)
                self.assertIn('c=IN IP4 '+args.host, answer)
                self.assertIn(f' {args.host} {args.udp_port} typ srflx', answer)
                self.assertNotIn(' typ relay', answer)
                # Emulate only the address translation on loopback. The UDP
                # port, candidate type, credentials and DTLS pin are unchanged.
                opened = asyncio.Event()
                channel.on('open', opened.set)
                simulated = answer.replace(args.host, args.bind)
                await peer.setRemoteDescription(RTCSessionDescription(sdp=simulated, type='answer'))
                await opened.wait()
        finally:
            runner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner
        self.assertIs(original, direct.server.web)
        self.assertFalse(args.pair_file.exists())

    async def test_only_inbound_peer_reflexive_ice_to_text_worker(self):
        self.args.udp_port = free_port(socket.SOCK_DGRAM)
        service = direct.DirectBackend(self.args)
        await service.start()
        self.addAsyncCleanup(service.close)
        peer, video, channel = await self.phone()
        packets = asyncio.Queue()

        def send(kind, **fields):
            channel.send(json.dumps(dict(type=kind, **fields)))

        channel.on('open', lambda: send('start', mode='screen', input='text'))
        channel.on('message', lambda raw: packets.put_nowait(json.loads(raw)))
        async with asyncio.timeout(6):
            # Pretend the phone only announced its private IP. The server must
            # wait for inbound checks, never send probes to that private host.
            offer = peer.localDescription.sdp.replace(LOCAL, '10.1.2.3')
            answer = await service.answer(offer)
            self.assertIn(f' {LOCAL} {self.args.udp_port} typ host', answer)
            self.assertEqual(sum(service.stats()['remote_udp'].values()), 0)
            await peer.setRemoteDescription(RTCSessionDescription(sdp=answer, type='answer'))
            self.assertEqual((await packets.get())['input'], 'text')
            self.assertEqual(peer.getTransceivers()[0].currentDirection, 'inactive')
            video.sender.replaceTrack(SyntheticScreen())
            send('tick', rev=1, at=1000)
            send('instruction', id=1, text='下一页')
            while (packet := await packets.get()).get('action') == 'WAIT':
                pass
            self.assertEqual(packet['action'], 'TAP:下一页')
            row = service.stats()
            self.assertTrue(row['direct_verified'])
            self.assertEqual((row['selected_local'], row['selected_remote']), ('host', 'prflx'))
            self.assertEqual((row['audio'], row['stun_enabled']), (0, False))
            send('stop')
            await self.api.empty.wait()
