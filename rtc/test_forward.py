"""Run with python -B test_forward.py. Only synthetic bytes and in-memory transports."""
import asyncio
import base64
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import forward
from forward import Forward, Pipe, packet_kind, phone_endpoint, relay_answer


HOST = '192.168.8.2'
PHONE = '192.168.8.3'
PORT = 51007
REMOTE = (PHONE, PORT)
CANDIDATE = f'a=candidate:7 1 udp 2113994751 {PHONE} {PORT} typ host'
STUN = bytes.fromhex('000100002112a442') + bytes(12)
SRTP = bytes.fromhex('80e0') + bytes(40)
SRTCP = bytes.fromhex('80c8') + bytes(32)
HELLO = bytes.fromhex('16fefd0000') + bytes(6) + b'\x00\x14' + bytes(20)


def b64(data):
    return base64.b64encode(data).decode('ascii')


def sdp():
    lines = ['v=0', 'a=group:BUNDLE 0 1 2', 'a=ice-ufrag:abcd', 'a=ice-pwd:'+'x'*24,
             'a=fingerprint:sha-256 '+':'.join(['AB']*32), 'a=setup:actpass']
    for mid, kind in enumerate(('audio', 'video', 'application')):
        profile = 'UDP/DTLS/SCTP webrtc-datachannel' if mid == 2 else 'UDP/TLS/RTP/SAVPF 96'
        lines += [f'm={kind} 9 {profile}', f'c=IN IP4 {PHONE}', f'a=mid:{mid}']
        if mid != 2:
            lines += ['a=rtcp-mux', f'a=rtcp:9 IN IP4 {PHONE}']
        lines += [CANDIDATE, f'a=remote-candidates:1 {PHONE} {PORT}', 'a=end-of-candidates']
    return '\r\n'.join(lines)+'\r\n'


class Framing(unittest.TestCase):
    def test_dtls13_unified_header(self):
        # RFC 9147. Explicit vectors exercise S (sequence width), L and epoch bits.
        for prefix in ('21ab', '2aabcd', '27ab0010', '2cabcd0010'):
            with self.subTest(prefix=prefix):
                raw = bytes.fromhex(prefix) + bytes(16)
                self.assertEqual(packet_kind(raw), 'dtls-protected')
                self.assertIsNone(packet_kind(raw[:-1]))
        short = bytes.fromhex('27ab0010') + bytes(16)
        tail = bytes.fromhex('2aabcd') + bytes(21)
        self.assertEqual(packet_kind(HELLO + short + tail), 'dtls-protected')
        for invalid in (short + b'\x2c', short + b'\x2c\x00\x00\x00',
                        b'\x31'+bytes(30), short + bytes(20),
                        bytes.fromhex('27ab000f')+bytes(15), short+b'\x00'):
            self.assertIsNone(packet_kind(invalid))

    def test_dtls12_records(self):
        ccs = bytes.fromhex('14fefd0000')+bytes(6)+bytes.fromhex('000101')
        finished = bytes.fromhex('16fefd0001')+bytes(6)+b'\x00\x20'+bytes(32)
        self.assertEqual(packet_kind(HELLO), 'dtls')
        self.assertEqual(packet_kind(ccs+finished), 'dtls-protected')
        for invalid in (HELLO[:-1], ccs+finished[:-1], HELLO+b'\x16', b'\x16\x00'+HELLO[2:]):
            self.assertIsNone(packet_kind(invalid))

    def test_binding_and_media_bounds(self):
        for message_type in ('0001','0101','0111','0011'):
            self.assertEqual(packet_kind(bytes.fromhex(message_type)+STUN[2:]), 'stun')
        for invalid in (b'', STUN[:-1], STUN + bytes(4), STUN[:4] + bytes(16),
                        bytes(1500), SRTP[:21], SRTCP[:21], b'\x8f'+SRTP[1:],
                        SRTP.ljust(1501, b'\x00')):
            self.assertIsNone(packet_kind(invalid))
        for data in (SRTP, SRTCP, SRTP.ljust(1500,b'\x00')):
            self.assertEqual(packet_kind(data), 'media')


class Bundle(unittest.TestCase):
    def test_only_paired_audio_candidate(self):
        self.assertEqual(phone_endpoint(sdp(), PHONE), REMOTE)
        extra = CANDIDATE.replace(PHONE, HOST)+'\r\n'+CANDIDATE
        self.assertEqual(phone_endpoint(sdp().replace(CANDIDATE,extra,1),PHONE),REMOTE)
        for wrong in (CANDIDATE.replace(PHONE,HOST), CANDIDATE.replace('udp','tcp'),
                      CANDIDATE.replace(' 1 udp',' 2 udp'), CANDIDATE.replace('typ host','typ srflx'),
                      CANDIDATE.replace('typ host','typ relay'), CANDIDATE.replace('51007','1023'),
                      CANDIDATE.replace('51007','65536'), CANDIDATE.replace(PHONE,'phone.local')):
            # Both later m-lines still contain a matching host candidate.
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                phone_endpoint(sdp().replace(CANDIDATE,wrong,1),PHONE)

    def test_require_secure_bundle(self):
        for before, after in (('BUNDLE 0 1 2','BUNDLE 1 0 2'), ('a=mid:2','a=mid:1'),
                              ('a=rtcp-mux','a=inactive'), ('UDP/TLS/RTP/SAVPF','RTP/AVP'),
                              ('UDP/DTLS/SCTP','SCTP'), ('a=ice-ufrag','a=x'),
                              ('a=ice-pwd','a=x'), ('a=fingerprint:sha-256','a=x')):
            bad = sdp().replace(before,after,1)
            with self.subTest(field=before):
                with self.assertRaises(ValueError):
                    phone_endpoint(bad, PHONE)
                with self.assertRaises(ValueError):
                    relay_answer(bad, HOST, 52000)

    def test_address_scope(self):
        for ip in ('10.0.0.1','172.31.255.7','192.168.1.2','100.64.0.4','100.127.255.1'):
            self.assertEqual(Forward(HOST,ip).phone,ip)
        for ip in ('127.0.0.1','0.0.0.0','::1','203.0.113.1','172.32.1.2','100.128.0.1',HOST):
            with self.assertRaises(ValueError):
                Forward(HOST,ip)
        for port in (0, 80, 65536):
            with self.assertRaises(ValueError):
                relay_answer(sdp(),HOST,port)

    def test_relay_rewrite_preserves_negotiation(self):
        result = relay_answer(sdp(), HOST, 52000)
        self.assertNotIn(PHONE,result)
        self.assertNotIn('a=remote-candidates:',result)
        self.assertEqual(result.count('a=end-of-candidates\r\n'),3)
        candidates = [line for line in result.splitlines() if line.startswith('a=candidate:')]
        self.assertEqual(len(candidates),3)
        self.assertEqual(len(set(candidates)),1)
        self.assertIn(f' {HOST} 52000 typ relay ', candidates[0])
        self.assertEqual(result.count(f'c=IN IP4 {HOST}\r\n'),3)
        self.assertEqual(result.count(f'a=rtcp:52000 IN IP4 {HOST}\r\n'),2)
        def negotiation(value):
            return [line for line in value.splitlines() if line.startswith('a=') and
                    not line.startswith(('a=candidate:', 'a=rtcp:', 'a=remote-candidates:'))]
        self.assertEqual(negotiation(result),negotiation(sdp()))


class Limits(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.clock = SimpleNamespace(monotonic=Mock(return_value=101.0))
        self.enterContext(patch.object(forward, 'time', self.clock))
        self.p = Pipe(SimpleNamespace(closed=False),REMOTE)
        self.p.udp = Mock()
        self.addAsyncCleanup(self.dispose)

    async def dispose(self):
        self.p.close()

    async def test_bidirectional_handshake_gate(self):
        p = self.p
        protected = bytes.fromhex('2b1234') + bytes(24)
        self.assertFalse(p.allowed(SRTP,'phone'))
        self.assertTrue(p.allowed(STUN,'phone'))
        self.assertFalse(p.allowed(protected,'phone'))
        self.assertTrue(p.allowed(STUN,'cloud'))
        self.assertTrue(p.allowed(HELLO,'cloud'))
        self.assertTrue(p.allowed(protected,'phone'))
        self.assertFalse(p.allowed(SRTP,'cloud'))
        self.assertFalse(p.allowed(SRTCP,'phone'))
        self.assertTrue(p.allowed(protected,'cloud'))
        self.assertTrue(p.allowed(SRTP,'phone'))
        self.assertTrue(p.allowed(SRTCP,'cloud'))

    async def test_exact_source_and_bounded_queue(self):
        p = self.p
        p.datagram_received(STUN,(HOST,PORT))
        p.datagram_received(STUN,(PHONE,PORT+1))
        self.assertFalse(p.queue)
        self.assertFalse(p.stun)
        for i in range(93):
            p.datagram_received(STUN[:-1]+bytes([i]),REMOTE)
        self.assertEqual(list(p.queue),[b64(STUN[:-1]+bytes([i])) for i in range(13,93)])

    async def test_browser_batch_limits(self):
        p = self.p
        for invalid in (None,b64(STUN),[b64(STUN)]*129,[None,{},'%',b64(STUN)+'!!','A'*2001]):
            p.deliver(invalid)
        p.udp.sendto.assert_not_called()
        p.deliver([b64(STUN)]*128)
        self.assertEqual(p.udp.sendto.call_count,128)
        p.udp.sendto.assert_called_with(STUN)

    async def test_rate_bytes_expiry(self):
        p = self.p
        for _ in range(600):
            self.assertTrue(p.allowed(STUN,'phone'))
        self.assertFalse(p.allowed(STUN,'phone'))
        self.assertTrue(p.allowed(STUN,'cloud'))
        self.clock.monotonic.return_value += 1
        big = STUN[:2]+(1480).to_bytes(2,'big')+STUN[4:]+bytes(1480)
        for _ in range(400):
            self.assertTrue(p.allowed(big,'phone'))
        self.assertFalse(p.allowed(STUN,'phone'))
        self.clock.monotonic.return_value = p.deadline
        for side in ('phone','cloud'):
            self.assertFalse(p.allowed(STUN,side))


class Transport(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # A simulated pairing should never print the live-link status.
        self.enterContext(patch.object(forward,'print',create=True))

    async def test_pairing_origin_and_code(self):
        cloud = Forward(HOST, PHONE)
        request = SimpleNamespace(host='127.0.0.1:42195',headers={'Origin':'https://example.invalid'})
        ws = SimpleNamespace(prepare=AsyncMock(),close=AsyncMock(),send_json=AsyncMock(),
                             receive_json=AsyncMock(return_value={'type':'pair','code':'wrong'}))
        with patch.object(forward.web,'WebSocketResponse',return_value=ws):
            with self.assertRaises(forward.web.HTTPForbidden):
                await cloud._connect(request)
            ws.prepare.assert_not_called()
            request.headers['Origin'] = forward.ORIGIN
            await cloud._connect(request)
            ws.send_json.assert_not_called()
            self.assertFalse(cloud.ready.is_set())

    async def test_reject_stale_or_addressed_packet_batches(self):
        cloud = Forward(HOST,PHONE)
        request = SimpleNamespace(host='127.0.0.1:42195',headers={'Origin':forward.ORIGIN})
        udp = Mock()
        p = cloud.pipe = Pipe(None,REMOTE)
        p.udp = udp
        p.answer.set_result(sdp())
        valid = dict(type='packets',id=p.id,packets=[b64(STUN)])

        class FakeWebSocket:
            prepare = AsyncMock()
            receive_json = AsyncMock(return_value=dict(type='pair',code=cloud.code))
            send_json = AsyncMock()
            close = AsyncMock()
            async def __aiter__(self):
                for msg in (dict(valid,id='old'),dict(valid,destination='elsewhere'),valid):
                    yield SimpleNamespace(type=forward.WSMsgType.TEXT,data=json.dumps(msg))

        with patch.object(forward.web,'WebSocketResponse',return_value=FakeWebSocket()) as factory:
            await cloud._connect(request)
        self.assertEqual(factory.call_args.kwargs['max_msg_size'],200000)
        udp.sendto.assert_called_once_with(STUN)
        udp.close.assert_called_once()
        self.assertIsNone(cloud.pipe)

    async def test_offer_to_packets_no_network(self):
        # The endpoint factory and WebSocket are doubles. No network service starts.
        cloud = Forward(HOST, PHONE)
        udp = Mock()
        udp.get_extra_info.return_value = (HOST,52000)
        endpoint = self.enterContext(patch.object(asyncio.get_running_loop(),
            'create_datagram_endpoint',new=AsyncMock(return_value=(udp,None))))
        with self.assertRaises(ConnectionError):
            await cloud.answer(sdp())
        endpoint.assert_not_called()
        sent = asyncio.Queue()
        async def send(message):
            await sent.put(message)
            if message['type']=='offer':
                cloud.pipe.answer.set_result(sdp())
        cloud.peer = SimpleNamespace(closed=False,send_json=send,close=AsyncMock())
        cloud.ready.set()
        self.addAsyncCleanup(cloud.close)
        result = await cloud.answer(sdp())
        self.assertEqual(result,relay_answer(sdp(),HOST,52000))
        self.assertEqual(endpoint.await_args.kwargs,dict(local_addr=(HOST,0),remote_addr=REMOTE))
        p = cloud.pipe
        self.assertRegex(p.id,r'^[0-9a-f]{24}$')
        self.assertEqual(sent.get_nowait(),dict(type='offer',id=p.id,sdp=sdp()))
        p.datagram_received(STUN,REMOTE)
        pkt = await asyncio.wait_for(sent.get(),1)
        self.assertEqual(pkt,dict(type='packets',id=p.id,packets=[b64(STUN)]))
        self.assertLessEqual(len(json.dumps(pkt)),200000)
        p.deliver([b64(STUN)])
        udp.sendto.assert_called_once_with(STUN)
        await cloud.close()
        self.assertIsNone(p.udp)
        udp.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
