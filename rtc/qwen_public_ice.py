"""Limit Colab signaling to IPv4 server-reflexive UDP candidates on disjoint networks."""
from ipaddress import ip_address

def public_sdp(sdp):
    keep = []
    n = 0
    for line in sdp.splitlines():
        if line.lower().startswith('a=candidate:'):
            parts = line.lower().split()
            if (len(parts)<8 or parts[6]!='typ' or parts[7] not in ('host','srflx','prflx')
                    or 'typ' in parts[8:]):
                raise ValueError("Unexpected ICE candidate")
            if parts[1:3] != ['1','udp'] or parts[7]!='srflx':
                continue
            address = ip_address(parts[4])
            if address.version!=4 or not address.is_global or address.is_multicast:
                continue
            if not 0 < int(parts[5]) < 65536:
                raise ValueError("Invalid ICE port")
            n += 1
        keep.append(line)
    if not n:
        raise ValueError("No public IPv4 UDP mapping")
    return '\r\n'.join(keep) + '\r\n'

def use_public_ice(backend):
    """Install only between sessions. The explicit forwarding mode does not use STUN."""
    if backend.serial.locked() or backend.signaling.locked() or not backend.stun:
        raise RuntimeError('Need an idle receiver with STUN')
    original = getattr(backend,'_prior_answer',backend.answer)
    async def answer(sdp, *, use_stun=True):
        if not use_stun:
            return await original(sdp, use_stun=False)
        return public_sdp(await original(public_sdp(sdp), use_stun=True))
    backend._prior_answer = original
    backend.answer = answer

def reset_public_ice(backend):
    if hasattr(backend,'_prior_answer'):
        backend.answer = backend._prior_answer
        del backend._prior_answer


def fixed_public_ice(backend, port=42205):
    """One bundled STUN socket on a single-interface Colab. No firewall changes."""
    import asyncio
    import socket
    from aioice import ice
    from aiortc import RTCSessionDescription
    if not 1024 <= port <= 65535:
        raise ValueError('Invalid UDP port')
    use_public_ice(backend)
    previous = backend._prior_answer

    class Meter(ice.StunProtocol):
        def __init__(self, conn):
            super().__init__(conn)
            self.sent = self.incoming = self.errors = 0
            self.count_peer = False

        def send_stun(self, message, addr):
            if self.count_peer:
                self.sent += 1
            super().send_stun(message,addr)

        def datagram_received(self,data,addr):
            if self.count_peer:
                self.incoming += 1
            super().datagram_received(data,addr)

        def error_received(self,exc):
            self.errors += 1

    async def answer(sdp, *, use_stun=True):
        if not use_stun:
            return await previous(sdp,use_stun=False)
        offer = public_sdp(sdp)
        async with backend.signaling:
            s = await backend._new(use_stun=True)
            try:
                pc = s.pc
                await pc.setRemoteDescription(RTCSessionDescription(sdp=offer,type='offer'))
                if not pc.sctp or any(t.receiver.transport is not pc.sctp.transport for t in pc.getTransceivers()):
                    raise ValueError('BUNDLE required')
                conn = pc.sctp.transport.transport._connection
                if not conn.stun_server or conn.turn_server:
                    raise ValueError('STUN only')

                async def gather(component,addresses,timeout=5):
                    ip, = [a for a in addresses if ip_address(a).version==4]
                    if component != 1:
                        raise ValueError('One component required')
                    transport, meter = await asyncio.get_running_loop().create_datagram_endpoint(
                        lambda: Meter(conn),local_addr=(ip,port))
                    conn._protocols.append(meter)
                    transport.get_extra_info('socket').setsockopt(
                        socket.SOL_SOCKET,socket.SO_RCVBUF,ice.turn.UDP_SOCKET_BUFFER_SIZE)
                    host = meter.local_candidate = ice.Candidate(
                        foundation=ice.candidate_foundation('host','udp',ip),component=1,
                        transport='udp',priority=ice.candidate_priority(1,'host'),
                        host=ip,port=port,type='host')
                    reflected,_ = await asyncio.wait_for(
                        ice.server_reflexive_candidate(meter,conn.stun_server),timeout)
                    s.ice_meter = meter
                    meter.count_peer = True
                    return [host,reflected]

                conn.get_component_candidates = gather
                await pc.setLocalDescription(await pc.createAnswer())
                reply = public_sdp(pc.localDescription.sdp)
                def count(description):
                    unique = {tuple(line.split()[4:6]) for line in description.splitlines()
                              if line.lower().startswith('a=candidate:')}
                    return dict(host=0, srflx=len(unique), prflx=0, relay=0)
                s.local_udp, s.remote_udp = count(reply), count(offer)
                return reply
            except BaseException:
                await s.stop()
                raise

    backend.answer = answer
