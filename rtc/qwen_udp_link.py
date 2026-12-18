"""Explicit f-mode experiment. One paired phone and one Colab BUNDLE peer.

Only SDP crosses the paired notebook widget. The Mac is a relay, never a
WebRTC endpoint. It has no DTLS, SRTP, SCTP, codec or inference implementation.
"""
import asyncio
import ipaddress
import secrets
import socket
import struct

import forward


def _public(host, port):
    ip = ipaddress.IPv4Address(host)
    if not ip.is_global or ip.is_multicast or ip.is_reserved or not 1024 <= port <= 65535:
        raise ValueError('Expected a public IPv4 UDP endpoint')
    return str(ip), port


def _mapped(data, tid):
    # Only a matching STUN Binding success from the selected discovery server.
    if (len(data) < 20 or len(data) > 1500 or len(data) % 4 or data[:2] != b'\x01\x01'
            or data[4:8] != b'\x21\x12\xa4\x42' or data[8:20] != tid
            or int.from_bytes(data[2:4], 'big') != len(data) - 20):
        return None
    pos, result = 20, None
    while pos < len(data):
        attr, size = struct.unpack_from('!HH', data, pos)
        pos += 4
        if pos + size > len(data):
            return None
        if attr == 0x20:
            if size != 8 or result is not None:
                return None
            family, port, addr = struct.unpack_from('!HHI', data, pos)
            if family != 1:
                return None
            try:
                result = _public(addr ^ 0x2112a442, port ^ 0x2112)
            except ValueError:
                return None
        pos += (size + 3) & ~3
    return result


def _offer(sdp, endpoint):
    # Retain the phone's BUNDLE, ICE credentials and certificate fingerprints.
    ip, port = _public(*endpoint)
    candidate = f'a=candidate:dive 1 UDP 1694498815 {ip} {port} typ srflx raddr 0.0.0.0 rport 0'
    head, *media = forward._sections(sdp)
    lines = []
    for part in (head, *media):
        for raw in part:
            if not raw.strip().lower().startswith(('a=candidate:', 'a=remote-candidates:', 'a=end-of-candidates')):
                lines.append(raw)
        if part is not head:
            lines.extend((candidate, 'a=end-of-candidates'))
    return '\r\n'.join(lines) + '\r\n'


def _remote(sdp):
    # Never use SDP c= or m= defaults, host candidates or packet sources
    # as alternative destinations. Only a single authenticated srflx tuple.
    endpoints = set()
    for index, part in enumerate(forward._sections(sdp)):
        for raw in part:
            line = raw.strip().lower()
            if line.startswith('a=remote-candidates:'):
                raise ValueError('Unexpected remote candidates')
            if not line.startswith('a=candidate:'):
                continue
            fields = line.split()
            if (not index or len(fields) < 8 or fields[1:3] != ['1', 'udp']
                    or fields[6:8] != ['typ', 'srflx'] or 'typ' in fields[8:]
                    or not fields[5].isdecimal() or len(fields[5]) > 5):
                raise ValueError('Only a server-reflexive UDP candidate is permitted')
            endpoints.add(_public(fields[4], int(fields[5])))
        if index == 1 and not endpoints:
            raise ValueError('Missing BUNDLE endpoint')
    if len(endpoints) != 1:
        raise ValueError('Ambiguous BUNDLE endpoint')
    return endpoints.pop()


class _Phone(asyncio.DatagramProtocol):
    def __init__(self, pair):
        self.pair = pair

    def datagram_received(self, data, addr):
        p = self.pair
        if not p.closed and addr == p.phone and p.remote and p.wan:
            p.pass_packet(data, 'phone', p.wan, p.remote)

    def error_received(self, exc):
        self.pair.counts['lan_errors'] += 1


class _Pair(asyncio.DatagramProtocol):
    def __init__(self, phone):
        self.phone = phone
        self.remote = self.lan = self.wan = self.discovery = None
        self.closed = False
        self.tid = secrets.token_bytes(12)
        self.mapping = asyncio.get_running_loop().create_future()
        # Share the existing framing, bidirectional handshake, rate and time
        # limits. The browser batching path is deliberately never opened.
        self.gate = forward.Pipe(None, phone)
        self.counts = self.gate.counters
        self.timer = asyncio.get_running_loop().call_later(180, self.close)

    async def discover(self):
        loop = asyncio.get_running_loop()
        addresses = await loop.getaddrinfo('stun.l.google.com', 19302,
                                           family=socket.AF_INET, type=socket.SOCK_DGRAM)
        self.discovery = _public(*addresses[0][4])
        self.wan, _ = await loop.create_datagram_endpoint(
            lambda: self, family=socket.AF_INET, local_addr=('0.0.0.0', 0))
        if self.closed:
            raise ConnectionError('Link stopped')
        request = b'\x00\x01\x00\x00\x21\x12\xa4\x42' + self.tid
        for timeout in (.5, 1, 2):
            self.wan.sendto(request, self.discovery)
            done, _ = await asyncio.wait((self.mapping,), timeout=timeout)
            if done:
                self.discovery = None
                return self.mapping.result()
        raise TimeoutError('No STUN mapping')

    async def activate(self, host, answer):
        remote = _remote(answer)
        if self.closed or remote == self.mapping.result():
            raise ValueError('Unavailable peer')
        self.lan, _ = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: _Phone(self), local_addr=(host, 0), remote_addr=self.phone)
        if self.closed:
            raise ConnectionError('Link stopped')
        reply = forward.relay_answer(answer, host, self.lan.get_extra_info('sockname')[1])
        self.remote = remote
        return reply

    def datagram_received(self, data, addr):
        if self.closed:
            return
        if self.discovery and addr == self.discovery and not self.mapping.done():
            endpoint = _mapped(data, self.tid)
            if endpoint:
                self.mapping.set_result(endpoint)
        elif self.remote and addr == self.remote and self.lan:
            self.pass_packet(data, 'cloud', self.lan, None)

    def pass_packet(self, data, side, transport, destination):
        if not self.gate.allowed(data, side):
            self.counts[side + '_blocked'] += 1
            return
        if destination is None:
            transport.sendto(data)  # Connected LAN socket, only the paired phone.
        else:
            transport.sendto(data, destination)
        self.counts[side + '_forwarded'] += 1

    def error_received(self, exc):
        self.counts['wan_errors'] += 1

    def close(self):
        self.closed = True
        self.timer.cancel()
        self.gate.close()
        self.mapping.cancel()
        if self.wan:
            self.wan.close()
            self.wan = None
        if self.lan:
            self.lan.close()
            self.lan = None


class UdpLink:
    """For server.serve(args, link, 'f') only. No direct or fallback mode."""
    def __init__(self, cloud, host, phone):
        self.cloud = cloud
        self.host, self.phone = forward._lan(host), forward._lan(phone)
        if self.host == self.phone:
            raise ValueError('Expected a distinct phone')
        self.lock = asyncio.Lock()
        self.pair = None
        self.exchange = None
        self.running = False

    async def start(self):
        await self.cloud.start()
        self.running = True

    async def answer(self, offer_sdp):
        phone = forward.phone_endpoint(offer_sdp, self.phone)
        async with self.lock:
            if not self.running:
                raise RuntimeError('Link stopped')
            if self.pair:
                self.pair.close()
            pair = self.pair = _Pair(phone)
            try:
                mapped = await asyncio.wait_for(pair.discover(), 6)
                if pair.closed:
                    raise ConnectionError('Link stopped')
                self.exchange = asyncio.create_task(self.cloud.answer(_offer(offer_sdp, mapped)))
                answer = await asyncio.wait_for(self.exchange, 29)
                return await pair.activate(self.host, answer)
            except BaseException:
                pair.close()
                raise
            finally:
                self.exchange = None

    def stats(self):
        p = self.pair
        return dict(mode='f', active=bool(p and p.remote and not p.closed),
                    stun_both=bool(p and len(p.gate.stun) == 2),
                    dtls_both=bool(p and len(p.gate.dtls) == 2),
                    **(dict(p.counts) if p else {}))

    async def close(self):
        self.running = False
        if self.pair:
            self.pair.close()
        # A custom signaling adapter may leave its pending answer unresolved.
        # Cancel that call only, never the HTTPS request handler owning us.
        if self.exchange and self.exchange is not asyncio.current_task():
            self.exchange.cancel()
        await self.cloud.close()
