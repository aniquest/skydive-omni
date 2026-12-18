"""No sockets, DNS or Colab access. All signaling and transport objects are doubles."""
import asyncio
import ipaddress
import socket
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import forward
import qwen_udp_link as udp
from test_forward import CANDIDATE, HELLO, HOST, PHONE, REMOTE, SRTP, STUN, sdp


# Synthetic IPv4s are passed to validators and in-memory transports only.
PUBLIC = ('1.2.3.4', 53456)
CLOUD = ('1.2.3.5', 43329)
DISCOVERY = ('1.2.3.7', 19302)
LAN_PORT = 42317
PROTECTED = bytes.fromhex('2b1234') + bytes(24)


def binding(tid, endpoint=PUBLIC, extra=b''):
    addr = int(ipaddress.IPv4Address(endpoint[0])) ^ 0x2112a442
    port = endpoint[1] ^ 0x2112
    return (struct.pack('!HHI12s', 0x101, 12 + len(extra), 0x2112a442, tid) + extra +
            struct.pack('!HHHHI', 0x20, 8, 1, port, addr))


class Formats(unittest.TestCase):
    def test_mapping_transaction_and_length(self):
        tid = b'Q' * 12
        valid = binding(tid)
        self.assertEqual(udp._mapped(valid, tid), PUBLIC)
        self.assertEqual(udp._mapped(binding(tid, extra=b'\x80\x22\x00\x01a\x00\x00\x00'), tid), PUBLIC)
        for n in range(len(valid)):
            self.assertIsNone(udp._mapped(valid[:n], tid))
        for bad in (binding(b'X' * 12), binding(tid, ('127.0.0.1', 42317)),
                    binding(tid, (PUBLIC[0], 80)), binding(tid, extra=valid[20:]),
                    valid[:4] + bytes(4) + valid[8:], valid[:22] + b'\xff\xff' + valid[24:],
                    valid[:24] + b'\x00\x02' + valid[26:]):
            self.assertIsNone(udp._mapped(bad, tid))

    def test_only_candidates_change(self):
        before = sdp()
        result = udp._offer(before, PUBLIC)
        self.assertNotIn(CANDIDATE, result)
        self.assertNotIn('a=remote-candidates:', result)
        self.assertEqual(udp._remote(result), PUBLIC)
        self.assertEqual(result.count(' typ srflx '), 3)
        self.assertEqual(result.count('a=end-of-candidates'), 3)
        def other(text):
            return [s for s in text.splitlines() if not s.startswith(
                ('a=candidate:', 'a=remote-candidates:', 'a=end-of-candidates'))]
        self.assertEqual(other(before), other(result))

    def test_reject_ambiguous_or_untrusted_answers(self):
        answer = udp._offer(sdp(), CLOUD)
        first = next(line for line in answer.splitlines() if line.startswith('a=candidate:'))
        for bad in [answer.replace(first, '', 1), answer.replace(' UDP ', ' TCP '),
                    answer.replace('typ srflx', 'typ host'), answer.replace('srflx', 'ReLaY'),
                    answer.replace('srflx', 'srflx typ relay'), answer.replace('a=ice-pwd:', 'a=x:'),
                    answer.replace('a=fingerprint:', 'a=x:'), answer.replace(CLOUD[0], PUBLIC[0], 1),
                    answer.replace('UDP/TLS/RTP/SAVPF', 'RTP/AVP', 1),
                    answer.replace(CLOUD[0], '192.168.1.10'), answer.replace(CLOUD[0], '224.0.0.1'),
                    answer.replace(CLOUD[0], 'invalid.local'), answer.replace(str(CLOUD[1]), '65536'),
                    answer.replace(str(CLOUD[1]), '53')]:
            with self.subTest(answer=bad), self.assertRaises(ValueError):
                udp._remote(bad)


class Link(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        loop = asyncio.get_running_loop()
        self.dns = self.enterContext(patch.object(loop, 'getaddrinfo', new=AsyncMock(
            return_value=[(socket.AF_INET, socket.SOCK_DGRAM, 17, '', DISCOVERY)])))
        self.open = self.enterContext(patch.object(loop, 'create_datagram_endpoint',
                                                   side_effect=self.endpoint))
        self.cloud = SimpleNamespace(start=AsyncMock(), close=AsyncMock(),
                                     answer=AsyncMock(return_value=udp._offer(sdp(), CLOUD)))
        self.link = udp.UdpLink(self.cloud, HOST, PHONE)
        self.addAsyncCleanup(self.link.close)
        await self.link.start()
        self.cloud.start.assert_awaited_once()
        self.lan = self.wan = None
        self.reply = True
        self.close_on_bind = None

    async def endpoint(self, factory, **kwargs):
        protocol = factory()
        device = Mock()
        if kwargs['local_addr'][0] == HOST:
            self.assertEqual(kwargs, dict(local_addr=(HOST, 0), remote_addr=REMOTE))
            self.local, self.lan = protocol, device
            device.get_extra_info.return_value = HOST, LAN_PORT
            side = 'lan'
        else:
            self.assertEqual(kwargs, dict(local_addr=('0.0.0.0', 0), family=socket.AF_INET))
            self.public, self.wan = protocol, device
            device.sendto.side_effect = self.respond
            side = 'wan'
        if self.close_on_bind == side:
            await self.link.close()
        return device, protocol

    def respond(self, data, addr):
        if addr != DISCOVERY:
            self.assertEqual(addr, CLOUD)
            return
        self.assertEqual(data[:8], b'\x00\x01\x00\x00\x21\x12\xa4\x42')
        response = binding(data[8:])
        self.public.datagram_received(response, CLOUD)
        self.public.datagram_received(binding(b'z' * 12), DISCOVERY)
        self.assertFalse(self.public.mapping.done())
        if self.reply:
            self.public.datagram_received(response, DISCOVERY)

    def stopped(self):
        self.assertFalse(self.link.stats()['active'])
        self.assertTrue(self.link.pair.closed)
        self.assertTrue(self.link.pair.timer.cancelled())
        self.assertTrue(self.link.pair.mapping.done())
        for device in self.wan, self.lan:
            if device is not None:
                device.close.assert_called_once()

    async def test_one_phone_one_cloud_authenticated_signaling(self):
        with self.assertRaises(ValueError):
            await self.link.answer(sdp().replace(PHONE, HOST))
        self.dns.assert_not_awaited()
        self.open.assert_not_awaited()
        reply = await self.link.answer(sdp())
        self.cloud.answer.assert_awaited_once_with(udp._offer(sdp(), PUBLIC))
        self.assertEqual(reply, forward.relay_answer(self.cloud.answer.return_value, HOST, LAN_PORT))
        self.assertEqual(self.open.await_count, 2)
        self.assertEqual(self.link.stats()['mode'], 'f')
        self.assertTrue(self.link.stats()['active'])
        self.assertFalse(self.link.stats()['stun_both'])
        self.assertFalse(self.link.stats()['dtls_both'])
        self.assertNotIn(PUBLIC[0], str(self.link.stats()))
        self.assertNotIn(PHONE, str(self.link.stats()))

    async def test_allow_only_expected_peers_and_handshake_order(self):
        await self.link.answer(sdp())
        self.wan.sendto.reset_mock()
        self.public.datagram_received(STUN, PUBLIC)
        self.public.datagram_received(STUN, (CLOUD[0], CLOUD[1] + 1))
        self.local.datagram_received(STUN, (PHONE, REMOTE[1] + 1))
        self.public.datagram_received(SRTP, CLOUD)
        self.local.datagram_received(PROTECTED, REMOTE)
        self.lan.sendto.assert_not_called()
        self.wan.sendto.assert_not_called()
        self.local.datagram_received(STUN, REMOTE)
        self.wan.sendto.assert_called_once_with(STUN, CLOUD)
        self.public.datagram_received(HELLO, CLOUD)
        self.lan.sendto.assert_not_called()
        self.public.datagram_received(STUN, CLOUD)
        self.lan.sendto.assert_called_once_with(STUN)
        self.assertTrue(self.link.stats()['stun_both'])
        self.local.datagram_received(PROTECTED, REMOTE)
        self.local.datagram_received(SRTP, REMOTE)
        self.assertEqual(self.wan.sendto.call_count, 2)
        self.public.datagram_received(PROTECTED, CLOUD)
        self.assertTrue(self.link.stats()['dtls_both'])
        self.public.datagram_received(SRTP, CLOUD)
        self.local.datagram_received(SRTP, REMOTE)
        self.local.datagram_received(b'bad', REMOTE)
        self.lan.sendto.assert_called_with(SRTP)
        self.wan.sendto.assert_called_with(SRTP, CLOUD)
        self.assertEqual(self.lan.sendto.call_count, 3)
        self.assertEqual(self.wan.sendto.call_count, 3)
        await self.link.close()
        self.stopped()
        self.cloud.close.assert_awaited_once()
        self.local.datagram_received(SRTP, REMOTE)
        self.public.datagram_received(SRTP, CLOUD)
        self.assertEqual(self.lan.sendto.call_count, 3)
        self.assertEqual(self.wan.sendto.call_count, 3)
        with self.assertRaises(RuntimeError):
            await self.link.answer(sdp())

    async def test_no_self_forward_or_relay_fallback(self):
        for bad in (udp._offer(sdp(), PUBLIC), forward.relay_answer(sdp(), HOST, LAN_PORT)):
            self.cloud.answer.return_value = bad
            with self.assertRaises(ValueError):
                await self.link.answer(sdp())
            self.stopped()
            self.assertIsNone(self.lan)

    async def test_session_replacement(self):
        await self.link.answer(sdp())
        prior = self.link.pair
        old_wan, old_lan = self.wan, self.lan
        await self.link.answer(sdp())
        old_wan.close.assert_called_once()
        old_lan.close.assert_called_once()
        self.assertTrue(prior.closed)
        self.assertTrue(self.link.stats()['active'])
        self.assertNotEqual(self.link.pair.tid, prior.tid)
        prior.datagram_received(STUN, CLOUD)
        self.lan.sendto.assert_not_called()

    async def test_stun_retries_then_timeout(self):
        self.reply = False
        with patch.object(udp.asyncio, 'wait', new=AsyncMock(return_value=(set(), set()))):
            with self.assertRaises(TimeoutError):
                await self.link.answer(sdp())
        self.assertEqual(self.wan.sendto.call_count, 3)
        self.stopped()
        self.cloud.answer.assert_not_awaited()

    async def test_cloud_timeout_and_cleanup(self):
        self.cloud.answer.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            await self.link.answer(sdp())
        self.stopped()
        self.assertIsNone(self.lan)

    async def test_cancel_negotiation(self):
        started = asyncio.Event()
        async def stall(offer):
            started.set()
            await asyncio.Event().wait()
        self.cloud.answer.side_effect = stall
        task = asyncio.create_task(self.link.answer(sdp()))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.stopped()
        self.assertFalse(self.link.lock.locked())

    async def test_close_interrupts_unresolved_custom_signaling(self):
        waiting = asyncio.Event()
        async def pending(offer):
            waiting.set()
            await asyncio.Event().wait()
        self.cloud.answer.side_effect = pending
        task = asyncio.create_task(self.link.answer(sdp()))
        await asyncio.wait_for(waiting.wait(), 1)
        await self.link.close()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        self.stopped()
        self.assertIsNone(self.link.exchange)
        self.assertFalse(self.link.lock.locked())

    async def test_close_during_lan_creation(self):
        self.close_on_bind = 'lan'
        with self.assertRaises(ConnectionError):
            await self.link.answer(sdp())
        self.stopped()

    async def test_close_during_wan_creation(self):
        self.close_on_bind = 'wan'
        with self.assertRaises(ConnectionError):
            await self.link.answer(sdp())
        self.stopped()
        self.wan.sendto.assert_not_called()
        self.cloud.answer.assert_not_awaited()


if __name__ == '__main__':
    unittest.main()
