"""Do not contact STUN servers. Only a local pair of bundled WebRTC peers."""
import asyncio
from ipaddress import ip_address
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aioice import ice
from backend import Backend
import qwen_public_ice as public


class PublicIceTests(unittest.IsolatedAsyncioTestCase):
    def test_public_sdp(self):
        base = 'a=candidate:1 1 UDP 99 8.8.8.8 45678 typ srflx'
        skipped = [base.replace('8.8.8.8', change) for change in
                   ['127.0.0.1','10.10.10.10','100.64.1.1','2001:db8::1','224.0.0.1']]
        skipped += [base.replace('UDP','tcp'),base.replace('srflx','host')]
        self.assertEqual(public.public_sdp('\n'.join(['v=0',base]+skipped)),
                         'v=0\r\n'+base+'\r\n')
        with self.assertRaises(ValueError):
            public.public_sdp('\n'.join(skipped))
        for bad in [base+' typ host',base.replace('srflx','ReLaY'),base.replace('45678','99999')]:
            with self.assertRaises(ValueError):
                public.public_sdp(base+'\n'+bad)

    async def test_forwarding_not_automatic(self):
        b = Backend(None,stun='stun:unused.local')
        b.answer = original = AsyncMock(return_value='f-mode')
        async with b.serial:
            with self.assertRaises(RuntimeError):
                public.use_public_ice(b)
        public.use_public_ice(b)
        public.fixed_public_ice(b)
        with self.assertRaises(ValueError):
            await b.answer('v=0')
        original.assert_not_called()
        self.assertEqual(await b.answer('v=0', use_stun=False), 'f-mode')
        original.assert_awaited_once_with('v=0',use_stun=False)
        public.reset_public_ice(b)
        self.assertIs(b.answer, original)

    async def test_fixed_port_loopback(self):
        addr='127.0.0.1'
        self.enterContext(patch.object(ice,'get_host_addresses',return_value=[addr]))
        self.enterContext(patch.object(public,'ip_address',lambda x:
                                      SimpleNamespace(version=4,is_global=True,is_multicast=False)
                                      if x==addr else ip_address(x)))
        async def fake_stun(proto,server):
            raw = proto.local_candidate
            return ice.Candidate('test',1,'udp',raw.priority,addr,raw.port,'srflx'),None
        self.enterContext(patch.object(ice,'server_reflexive_candidate',fake_stun))
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as temp:
            temp.bind((addr,0))
            port=temp.getsockname()[1]
        b = Backend(None,stun='stun:unused.local')
        self.addAsyncCleanup(b.close)
        await b.start()
        public.fixed_public_ice(b,port)
        peer=RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(peer.close)
        peer.addTransceiver('audio',direction='sendonly')
        peer.addTransceiver('video',direction='sendonly')
        channel=peer.createDataChannel('dive',ordered=True)
        ready=asyncio.Event()
        channel.on('open',ready.set)
        await peer.setLocalDescription(await peer.createOffer())
        reply=await b.answer(peer.localDescription.sdp.replace(' typ host',' typ srflx'))
        self.assertIn(' '+str(port)+' typ srflx',reply)
        self.assertNotIn(' typ host',reply)
        await peer.setRemoteDescription(RTCSessionDescription(sdp=reply,type='answer'))
        await asyncio.wait_for(ready.wait(),5)
        self.assertGreater(b.session.ice_meter.incoming,0)
        self.assertGreater(b.session.ice_meter.sent,0)
        self.assertEqual(b.session.local_udp['relay'],0)
