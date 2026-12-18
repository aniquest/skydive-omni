"""Local VP8/Opus and reliable SCTP integration tests. No STUN, model, phone or camera."""
import asyncio
import base64
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import time
import unittest
from unittest.mock import patch


import signal, os
class _DummyPipe:
    def __init__(self, command):
        self.command = command
        self.process = None
        self.broken = False

    async def read(self):
        while True:
            line = await self.process.stdout.readline()
            if not line:
                raise EOFError
            if line.startswith(b'DIVE_REPLY '):
                row = json.loads(line[len(b'DIVE_REPLY '):])
                if not isinstance(row, dict):
                    raise ValueError
                return row

    async def start(self):
        self.process = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
        try:
            row = await asyncio.wait_for(self.read(), 300)
            if not row.get('model') or not row.get('gpu') or 'seq' in row:
                raise ValueError
        except BaseException:
            await self.close()
            raise RuntimeError('模型未就绪') from None

    async def ask(self, sid, seq, **fields):
        if self.broken or self.process.returncode is not None:
            raise RuntimeError('模型连接中断')
        try:
            async with asyncio.timeout(50 if seq == 0 else 10):
                raw = json.dumps(dict(sid=sid, seq=seq, **fields), separators=(',', ':'))
                self.process.stdin.write(raw.encode() + b'\n')
                await self.process.stdin.drain()
                row = await self.read()
                if row.get('sid') != sid or type(row.get('seq')) is not int or row['seq'] != seq:
                    raise ValueError
        except BaseException:
            # A timed-out read could leave an old reply in the next session's stream.
            self.broken = True
            raise
        if row.get('error'):
            raise RuntimeError('推理失败')
        return row

    async def close(self):
        proc, self.process = self.process, None
        if proc is None:
            return
        proc.stdin.close()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                await asyncio.wait_for(proc.wait(), 2)
                return
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
        await asyncio.wait_for(proc.wait(), 3)


def dummy():
    from PIL import Image
    def send(**fields):
        print('DIVE_REPLY '+json.dumps(fields),flush=True)
    send(model='dummy',gpu='none')
    sid = None
    for line in sys.stdin:
        msg=json.loads(line)
        seq=msg['seq']
        if seq==0:
            assert sid is None
            sid, step, mode=msg['sid'],msg['step'],msg['mode']
            last=0
            send(sid=sid,seq=0,ready=True,step=step)
        elif seq==-1:
            assert sid==msg['sid']
            send(sid=sid,seq=-1)
            sid=None
        else:
            assert msg['sid']==sid and seq==last+1
            last=seq
            assert len(base64.b64decode(msg['pcm'],validate=True))==32*step
            with Image.open(io.BytesIO(base64.b64decode(msg['jpeg'],validate=True))) as frame:
                assert frame.format=='JPEG' and frame.size==(160,96)
                frame.load()
            if mode=='board':
                time.sleep(.62)
            action='RIGHT' if mode=='board' else ('TAP:7' if step==400 else 'TAP:unsafe\nline')
            send(sid=sid,seq=seq,action=action,ms=620 if mode=='board' else 0)


if __name__=='__main__' and '--dummy' in sys.argv:
    dummy()
    sys.exit(0)

from aiortc import (AudioStreamTrack, VideoStreamTrack, RTCConfiguration,
                    RTCPeerConnection, RTCSessionDescription)
from av import AudioFrame, VideoFrame
from backend import Backend, _Session, _guard_vp8_padding, _udp_candidate_counts


class IceDiagnostics(unittest.TestCase):
    def test_reports_only_unique_udp_counts(self):
        sdp = '\r\n'.join([
            'a=ice-pwd:unrelated',
            'a=candidate:f 1 UDP 10 sample.invalid 1234 typ host',
            'a=candidate:f 1 udp 10 sample.invalid 1234 typ host generation 0',
            'a=candidate:g 1 udp 20 reflexive.invalid 2345 typ srflx',
            'a=candidate:h 1 udp 20 reflexive.invalid 2346 typ srflx',
            'a=candidate:i 1 udp 30 other.invalid 3456 typ relay',
            'a=candidate:j 1 tcp 40 sample.invalid 4567 typ host',
            'a=candidate:k 1 udp 50 sample.invalid 5678 typ unknown',
            'a=candidate:incomplete',
        ])
        self.assertEqual(_udp_candidate_counts(sdp), dict(host=1, srflx=2, prflx=0, relay=1))


class PaddingTest(unittest.TestCase):
    def test_vp8_survives_padding_after_first_picture(self):
        from fractions import Fraction
        from aiortc.codecs.vpx import Vp8Decoder, Vp8Encoder, VpxPayloadDescriptor
        from aiortc.jitterbuffer import JitterBuffer
        from aiortc.rtp import RtpPacket
        from aiortc.rtcrtpreceiver import StreamStatistics

        installed = Vp8Decoder.decode
        _guard_vp8_padding()
        self.assertIs(Vp8Decoder.decode, installed)
        before = installed.dive_empty_frames
        encoder, decoder = Vp8Encoder(), Vp8Decoder()
        jitter = JitterBuffer(capacity=512, is_video=True)
        stats = StreamStatistics(90000)
        frames, timestamps = [], []

        def feed(ts, data, marker):
            packet = RtpPacket(payload_type=96, marker=marker, ssrc=7,
                               sequence_number=100+stats.packets_received,
                               timestamp=ts, payload=data)
            if not data:
                packet.padding_size = 230
            packet = RtpPacket.parse(packet.serialize())
            stats.add(packet)
            packet._data = VpxPayloadDescriptor.parse(packet.payload)[1] if packet.payload else b''
            for unit in jitter.add(packet)[1]:
                frames.extend(decoder.decode(unit))

        for idx in range(27):
            picture = VideoFrame(320, 160, 'yuv420p')
            picture.pts, picture.time_base = idx*6000, Fraction(1, 90000)
            for plane, value in zip(picture.planes, (60+idx*4,120,140)):
                plane.update(bytes([value])*plane.buffer_size)
            payloads, ts = encoder.encode(picture, force_keyframe=idx in (0, 4, 10))
            timestamps.append(ts)
            for j, payload in enumerate(payloads):
                feed(ts, payload, j == len(payloads)-1)
            if idx == 0:
                for _ in range(4):
                    feed(ts, b'', False)
        self.assertEqual(stats.packets_lost, 0)
        self.assertEqual([f.pts for f in frames], timestamps)
        self.assertEqual(installed.dive_empty_frames - before, 1)


class Video(VideoStreamTrack):
    async def recv(self):
        pts, clock=await self.next_timestamp()
        frame=VideoFrame(width=160,height=96,format='yuv420p')
        for plane, value in zip(frame.planes,(40+(pts//3000)%170,120,130)):
            plane.update(bytes([value])*plane.buffer_size)
        frame.pts,frame.time_base=pts,clock
        return frame


class Client:
    def __init__(self, backend, mode):
        self.b=backend
        self.mode=mode
        self.pc=RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.messages=asyncio.Queue()
        self.ticker=self.channel=None
        self.rev=0
        self.pc.on('datachannel',self.attach)

    def attach(self, channel):
        self.channel=channel
        assert channel.label=='dive' and channel.ordered
        channel.on('message',lambda raw:self.messages.put_nowait(json.loads(raw)))
        def begin():
            self.send(type='start',mode=self.mode)
        if channel.readyState=='open':
            begin()
        else:
            channel.on('open',begin)

    def send(self, **fields):
        self.channel.send(json.dumps(fields))

    async def ticks(self):
        while self.channel.readyState=='open':
            self.rev+=1
            self.send(type='tick',rev=self.rev,at=10000+self.rev*200)
            await asyncio.sleep(.2)

    async def open(self,server_first=False):
        if server_first:
            self.pc.addTrack(Video())
            self.pc.addTrack(AudioStreamTrack())
            offer=await self.b.offer()
            await self.pc.setRemoteDescription(RTCSessionDescription(sdp=offer,type='offer'))
            await self.pc.setLocalDescription(await self.pc.createAnswer())
            await self.b.accept(self.pc.localDescription.sdp)
            sdp=offer
        else:
            # Match Android. Negotiate first and only attach sources after ready.
            audio=self.pc.addTransceiver('audio',direction='sendonly')
            video=self.pc.addTransceiver('video',direction='sendonly')
            self.attach(self.pc.createDataChannel('dive',ordered=True))
            await self.pc.setLocalDescription(await self.pc.createOffer())
            sdp=await self.b.answer(self.pc.localDescription.sdp)
            await self.pc.setRemoteDescription(RTCSessionDescription(sdp=sdp,type='answer'))
        assert 'vp8/90000' in sdp.lower() and 'opus/48000' in sdp.lower()
        assert 'h264/' not in sdp.lower()
        assert await self.read()==dict(type='ready',step=self.b.step)
        if not server_first:
            audio.sender.replaceTrack(AudioStreamTrack())
            video.sender.replaceTrack(Video())
        self.ticker=asyncio.create_task(self.ticks())

    async def read(self):
        return await asyncio.wait_for(self.messages.get(),6)

    async def close(self):
        if self.ticker:
            self.ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.ticker
            self.ticker=None
        if self.channel and self.channel.readyState=='open':
            self.send(type='stop')
            await asyncio.sleep(.04)
        await self.pc.close()


class Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Restrict ICE candidates to the machine running this test.
        self.enterContext(patch('aioice.ice.get_host_addresses',return_value=['127.0.0.1']))

    async def backend(self, model=False, step=400):
        engine=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--dummy'] if model else None
        b=Backend(_DummyPipe(engine) if engine else None,step=step)
        self.addAsyncCleanup(b.close)
        await b.start()
        return b

    async def client(self,b,mode='board',server_first=False):
        peer=Client(b,mode)
        self.addAsyncCleanup(peer.close)
        await peer.open(server_first)
        return peer

    async def test_wait_only(self):
        b=await self.backend()
        peer=await self.client(b)
        for seq in (1,2,3):
            row=await peer.read()
            self.assertEqual((row['type'],row['seq'],row['action'],row['ms']),('action',seq,'WAIT',0))
            self.assertGreaterEqual(row['audio'],seq*400)
            self.assertGreater(row['video'],0)
            self.assertEqual(row['at'],10000+200*row['rev'])
        stats=b.stats()
        self.assertEqual((stats['calls'],stats['actions'],stats['responses']),(0,0,3))
        self.assertGreater(stats['packets_received'],0)
        self.assertGreater(stats['video_fps'],10)
        self.assertEqual(stats['overruns'],0)

    async def test_both_directions_and_slow_engine(self):
        b=await self.backend(True)
        peer=await self.client(b)
        row=await peer.read()
        self.assertEqual(row['action'],'RIGHT')
        self.assertGreaterEqual(row['ms'],600)
        self.assertGreaterEqual(row['audio'],800)
        self.assertGreater(row['video'],15)
        self.assertLess(row['rev'],peer.rev)
        self.assertEqual(row['at'],10000+200*row['rev'])
        self.assertGreaterEqual(b.stats()['calls'],1)
        # Stop while a later request is in flight and immediately negotiate another peer.
        await peer.close()
        other=await self.client(b,'screen',True)
        second=await other.read()
        self.assertEqual((second['seq'],second['action']),(1,'TAP:7'))

    async def test_bad_action_and_control(self):
        b=await self.backend(True,500)
        peer=await self.client(b,'screen')
        row=await peer.read()
        self.assertEqual((row['action'],row['seq']),('WAIT',1))
        peer.send(type='tick',at=1,rev='oops')
        self.assertEqual((await peer.read())['type'],'error')

    async def test_recover_after_invalid_sdp(self):
        b=await self.backend(step=1000)
        with self.assertRaises(ValueError):
            await b.answer('invalid')
        peer=await self.client(b)
        row=await peer.read()
        self.assertEqual(row['action'],'WAIT')
        self.assertGreaterEqual(row['audio'],1000)

    async def test_forward_failure_does_not_disable_next_direct_stun(self):
        b=await self.backend()
        b.stun='stun:example.invalid'
        # Inspect the configuration passed to aiortc without ever contacting STUN.
        with patch('backend.RTCConfiguration',side_effect=lambda **kw: RTCConfiguration(iceServers=[])) as cfg:
            with self.assertRaises(ValueError):
                await b.answer('invalid',use_stun=False)
            self.assertFalse(b.stats()['stun_enabled'])
            self.assertEqual(cfg.call_args.kwargs['iceServers'],[])
            await self.client(b)
            self.assertEqual([s.urls for s in cfg.call_args.kwargs['iceServers']],['stun:example.invalid'])
        stats=b.stats()
        self.assertTrue(stats['stun_enabled'])
        for side in ('local_udp','remote_udp'):
            self.assertGreater(stats[side]['host'],0)
            self.assertEqual(stats[side]['srflx'],0)

    async def test_pcm_order_and_overload(self):
        b=await self.backend()
        s=_Session(b)
        self.addAsyncCleanup(self.dispose,s)
        s.ready=True
        class Synthetic:
            kind='audio'
            count=0
            async def recv(self):
                frame=AudioFrame(format='s16',layout='mono',samples=320)
                frame.sample_rate=16000
                frame.planes[0].update(struct.pack('<320h', *([self.count]*320)))
                self.count+=1
                if self.count==41:
                    await hold.wait()
                return frame
        hold=asyncio.Event()
        s.track(Synthetic())
        await asyncio.sleep(.02)
        actual=b''.join(s.queue.get_nowait() for _ in range(2))
        self.assertEqual(actual,b''.join(struct.pack('<h',i)*320 for i in range(40)))
        hold.set()
        await asyncio.wait_for(s.drains['audio'],2)
        self.assertEqual(s.stats()['overruns'],1)
        self.assertEqual(s.stats()['max_queue_ms'],2000)

    async def dispose(self,s):
        await s.stop()


if __name__=='__main__':
    unittest.main()
