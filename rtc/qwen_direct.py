"""Serve Dive text + WebRTC on an authorized remote Linux GPU.

Requires a resident Qwen worker (dive_context.sock), aiortc 1.17.2 and
aioice 0.15.1. Allow the phone's HTTPS and UDP egress addresses in the
firewall. With --bind, both ports must be mapped 1:1, unchanged, from
--host to --bind. Ordinary Colab egress does not establish such a mapping.
This launcher never creates cloud resources, changes firewall rules, starts
a model, or falls back to a relay.
"""
import argparse
import asyncio
import ipaddress
import os
from pathlib import Path
import socket
import stat
import sys
from types import SimpleNamespace
from unittest.mock import patch

from aioice import ice
from aiortc import RTCSessionDescription

from backend import Backend, _udp_candidate_counts
from qwen_continuous import ContextClient, ContinuousFlow
import server


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--remote-linux-gpu', required=True, action='store_true',
                   help='explicitly select this authorized remote instance')
    p.add_argument('--host', required=True, help='public IPv4 for pairing, TLS and ICE')
    p.add_argument('--bind', help='local RFC1918 address behind a fixed 1:1 mapping')
    p.add_argument('--phone', required=True, help='allowed phone IPv4 for HTTPS')
    p.add_argument('--phone-udp', help='allowed phone IPv4 for ICE, defaults to --phone')
    p.add_argument('--context-socket', type=Path, required=True,
                   help='existing private Unix socket of the loaded Qwen worker')
    p.add_argument('--pair-file', type=Path, required=True,
                   help='new temporary 0600 file for the secret pairing code')
    p.add_argument('--port', type=int, default=42204, help='fixed HTTPS port (42204)')
    p.add_argument('--udp-port', type=int, default=42205, help='single BUNDLE port (42205)')
    p.add_argument('--minutes', type=int, default=30, help='1 to 120, defaults to 30')
    args = p.parse_args(argv)
    args.bind = args.bind or args.host
    args.phone_udp = args.phone_udp or args.phone
    return args


def check_target(args):
    if not args.remote_linux_gpu or sys.platform != 'linux':
        raise RuntimeError('Select a remote Linux GPU with --remote-linux-gpu.')
    for value in (args.host, args.phone, args.phone_udp):
        ip = ipaddress.IPv4Address(value)
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            raise ValueError('Supply public unicast IPv4 addresses for the GPU and phone.')
    local = ipaddress.IPv4Address(args.bind)
    private = ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')
    if args.bind != args.host and not any(local in ipaddress.ip_network(net) for net in private):
        raise ValueError('A distinct --bind must be the private side of the mapping.')
    if args.bind not in ice.get_host_addresses(use_ipv4=True, use_ipv6=False):
        raise ValueError('The bind address must belong to this instance.')
    if not 1 <= args.minutes <= 120 or not all(1024 <= p <= 65535 for p in (args.port, args.udp_port)):
        raise ValueError('Use ports 1024-65535 and a lifetime of 1-120 minutes.')
    info = args.context_socket.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError('Use a private Unix socket owned by the current GPU user.')


def direct_offer(sdp, phone):
    """Never probe arbitrary addresses from SDP. Allow inbound peer-reflexive ICE."""
    lines = []
    for raw in sdp.splitlines():
        line = raw.strip().lower()
        if line.startswith('a=candidate:'):
            fields = line.removeprefix('a=candidate:').split()
            if (len(fields) < 8 or fields[6] != 'typ' or fields[7] not in ('host', 'srflx', 'prflx')
                    or 'typ' in fields[8:]):
                raise ValueError('Relay or malformed ICE candidate')
            if fields[1:3] != ['1', 'udp'] or fields[4] != phone:
                continue
            if not 1 <= int(fields[5]) <= 65535:
                raise ValueError('Invalid ICE port')
        # Without srflx, end-of-candidates would prune the component before
        # the phone can send an authenticated check from its actual NAT port.
        if line != 'a=end-of-candidates':
            lines.append(raw)
    return '\r\n'.join(lines) + '\r\n'


class _PhoneProtocol(ice.StunProtocol):
    def __init__(self, connection, args):
        super().__init__(connection)
        self.phone = args.phone_udp
        mapped = args.bind != args.host
        kind = 'srflx' if mapped else 'host'
        self.local_candidate = ice.Candidate(
            foundation=ice.candidate_foundation(kind, 'udp', args.host),
            component=1, transport='udp', priority=ice.candidate_priority(1, kind),
            host=args.host, port=args.udp_port, type=kind,
            related_address='0.0.0.0' if mapped else None, related_port=0 if mapped else None)

    def datagram_received(self, data, addr):
        if addr[0] == self.phone:
            super().datagram_received(data, addr)


class DirectBackend(Backend):
    """One bundled, filtered UDP socket on the same VM as the loaded worker."""
    def __init__(self, args):
        self.args = args
        client = ContextClient(args.context_socket)
        super().__init__(None, stun=None, text_factory=lambda peer: ContinuousFlow(peer, client))

    async def start(self):
        # A crashed worker can leave a socket file. Probe for a listener before
        # publishing the pairing file. EOF without an open message runs no task.
        _, writer = await asyncio.wait_for(asyncio.open_unix_connection(self.args.context_socket), 4)
        writer.close()
        await writer.wait_closed()
        await super().start()

    def _configure_ice(self, session):
        pc, args = session.pc, self.args
        tracks = pc.getTransceivers()
        if (not pc.sctp or len(tracks) != 2 or
                any(t.receiver.transport is not pc.sctp.transport for t in tracks)):
            raise ValueError('One BUNDLE transport is required')
        # Keep Android's standby m-line in BUNDLE without negotiating audio.
        for track in tracks:
            if track.kind == 'audio':
                track.direction = 'inactive'
        conn = pc.sctp.transport.transport._connection
        if conn.stun_server or conn.turn_server or not hasattr(conn, 'get_statistics'):
            raise RuntimeError('Expected direct ICE with aioice 0.15.1')

        # aioice has no public port selector. Override this connection only,
        # after BUNDLE negotiation and before setLocalDescription gathers ICE.
        async def gather(component, addresses, timeout=5):
            if component != 1:
                raise ValueError('Only one bundled component is supported')
            transport, protocol = await asyncio.get_running_loop().create_datagram_endpoint(
                lambda: _PhoneProtocol(conn, args), local_addr=(args.bind, args.udp_port))
            conn._protocols.append(protocol)
            transport.get_extra_info('socket').setsockopt(
                socket.SOL_SOCKET, socket.SO_RCVBUF, ice.turn.UDP_SOCKET_BUFFER_SIZE)
            return [protocol.local_candidate]

        conn.get_component_candidates = gather
        session.direct_ice = conn
        # We left ICE open for peer-reflexive checks. Bound the wait if the
        # caller disappears or if a cloud firewall drops those datagrams.
        deadline = asyncio.get_running_loop().call_later(30, session.stop)

        @pc.on('connectionstatechange')
        def verify():
            if pc.connectionState in ('connected', 'failed', 'closed'):
                deadline.cancel()
            if pc.connectionState == 'connected' and not self.selected_pair(session):
                session.stop('未确认直连路径')

    def selected_pair(self, session):
        conn = getattr(session, 'direct_ice', None)
        if conn is None or session.pc.iceConnectionState != 'completed':
            return None
        pairs = [p for p in conn.get_statistics() if p.selected]
        if len(pairs) != 1:
            return None
        pair = pairs[0]
        local, remote = pair.local_candidate, pair.remote_candidate
        if (pair.state == 'succeeded' and local.type in ('host', 'srflx')
                and remote.type in ('host', 'srflx', 'prflx')
                and local.transport.lower() == remote.transport.lower() == 'udp'
                and (local.host, local.port) == (self.args.host, self.args.udp_port)
                and remote.host == self.args.phone_udp):
            return pair
        return None

    async def answer(self, offer_sdp):
        offer = direct_offer(offer_sdp, self.args.phone_udp)
        async with self.signaling:
            session = await self._new(use_stun=False)
            try:
                pc = session.pc
                await pc.setRemoteDescription(RTCSessionDescription(sdp=offer, type='offer'))
                session.remote_udp = _udp_candidate_counts(offer)
                self._configure_ice(session)
                await pc.setLocalDescription(await pc.createAnswer())
                answer = pc.localDescription.sdp
                session.local_udp = _udp_candidate_counts(answer)
                if session.local_udp['relay'] or sum(session.local_udp.values()) != 1:
                    raise ValueError('Expected exactly one direct UDP address')
                return answer
            except BaseException:
                await session.stop()
                raise

    def stats(self):
        row = super().stats()
        pair = self.selected_pair(self.session)
        if row:
            row['direct_verified'] = pair is not None
        if pair:
            row.update(udp_port=pair.local_candidate.port, selected_local=pair.local_candidate.type,
                       selected_remote=pair.remote_candidate.type)
        return row


async def main(args):
    check_target(args)
    service = DirectBackend(args)
    # server.serve uses args.host for the certificate, pairing and TCP bind.
    # Override just its listener when those two addresses differ. Keep public
    # identity, authorization, lifetime, private pairing and cleanup unchanged.
    if args.host == args.bind:
        return await server.serve(args, service, 'd')
    web = SimpleNamespace(**vars(server.web))
    site = web.TCPSite
    web.TCPSite = lambda runner, host, port, **kw: site(runner, args.bind, port, **kw)
    with patch.object(server, 'web', web):
        await server.serve(args, service, 'd')


if __name__ == '__main__':
    asyncio.run(main(parse_args()))
