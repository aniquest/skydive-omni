"""Single-owner WebRTC receiver. Signaling and access control belong to the caller."""
import asyncio
import base64
import contextlib
import collections
import io
import json
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass

from aiortc import (RTCConfiguration, RTCIceServer, RTCPeerConnection,
                    RTCRtpReceiver, RTCSessionDescription)
from aiortc.codecs.vpx import Vp8Decoder
from aiortc.mediastreams import MediaStreamError
from av import AudioResampler
from PIL import Image

# aiortc logs full session descriptions at DEBUG. Do not inherit verbose app levels.
for name in ('aiortc', 'aiortc.rtcpeerconnection', 'aioice'):
    logging.getLogger(name).setLevel(logging.WARNING)


def _guard_vp8_padding():
    # libwebrtc sends valid RTP padding between pictures. aiortc 1.17.2 can
    # release these packets as an empty jitter frame. PyAV interprets an empty
    # packet as end-of-stream, so skip it only after sequence accounting.
    original = Vp8Decoder.decode
    if hasattr(original, 'dive_empty_frames'):
        return

    def decode(self, encoded_frame):
        if not encoded_frame.data:
            decode.dive_empty_frames += 1
            return []
        return original(self, encoded_frame)

    decode.dive_empty_frames = 0
    Vp8Decoder.decode = decode


_guard_vp8_padding()


def _prepare_picture(frame, tagged):
    image = frame.to_image()
    tag = None
    if tagged:
        # The test source prefixes its square viewport with 16 monochrome
        # revision bits, MSB first. Video and SCTP can arrive in either order.
        # Strip the entire header before passing the viewport to the model.
        w = image.width
        band = image.height - w
        if band < 2 or abs(band - w / 16) > 2:
            return None, None
        tag = 0
        for i in range(16):
            level = sum(image.getpixel(((2*i+1)*w//32, band//2))[:3]) / 3
            if 80 < level < 175:
                return None, None
            tag = (tag << 1) | int(level >= 175)
        image = image.crop((0, band, w, image.height))
    if image.width * image.height > 1048576:
        image.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
    stream = io.BytesIO()
    image.save(stream, 'JPEG', quality=92 if tagged else 86)
    return base64.b64encode(stream.getvalue()).decode('ascii'), tag


@dataclass(frozen=True)
class _Picture:
    number: int
    tick: tuple | None
    received: float
    media_time: float
    jpeg: str
    tag: int | None
    prepared: float


class _MediaClock:
    """Estimate media time using each track's PTS and minimum receive offset.

    RTP clocks start independently. This compensates for local jitter, not the
    unknown difference in one-way transit times of the two tracks.
    """
    def __init__(self):
        self.offset = None

    def observe(self, frame, received):
        if frame.pts is None or frame.time_base is None:
            return received
        t = float(frame.pts * frame.time_base)
        offset = received - t
        if self.offset is None or offset < self.offset:
            self.offset = offset
        return self.offset + t


def _action(value, mode):
    if isinstance(value, str):
        if value in ('WAIT', 'STOP'):
            return value
        if mode == 'board' and value in ('LEFT', 'RIGHT'):
            return value
        if mode == 'target' and re.fullmatch(r'TAP:坐标@(?:[0-9]{1,3}|1000),(?:[0-9]{1,3}|1000)', value):
            return value
        if mode == 'screen' and re.fullmatch(r'TAP:[^\x00-\x1f\x7f]{1,1000}', value):
            return value
    return 'WAIT'


def _udp_candidate_counts(sdp):
    """Count advertised UDP endpoints once across BUNDLE sections, never log SDP."""
    unique = {kind: set() for kind in ('host', 'srflx', 'prflx', 'relay')}
    for line in sdp.splitlines():
        if not line.startswith('a=candidate:'):
            continue
        fields = line.split(maxsplit=8)
        if len(fields) < 8 or fields[2].lower() != 'udp' or fields[6].lower() != 'typ':
            continue
        kind = fields[7].lower()
        if kind in unique:
            unique[kind].add((fields[1], fields[4], fields[5]))
    return {kind: len(items) for kind, items in unique.items()}


class _Session:
    def __init__(self, parent, *, use_stun=True):
        self.parent = parent
        self.step = parent.step
        self.sid = secrets.token_hex(12)
        # A forwarded peer uses loopback-style delivery inside the VM. Keep its
        # ICE configuration separate from every direct peer, even on failure.
        servers = [RTCIceServer(urls=parent.stun)] if use_stun and parent.stun else []
        self.stun_enabled = bool(servers)
        self.local_udp = _udp_candidate_counts('')
        self.remote_udp = _udp_candidate_counts('')
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        for kind, allowed in (('audio', {'audio/opus'}), ('video', {'video/vp8','video/rtx'})):
            tx = self.pc.addTransceiver(kind, direction='recvonly')
            codecs = RTCRtpReceiver.getCapabilities(kind).codecs
            tx.setCodecPreferences([c for c in codecs if c.mimeType.lower() in allowed])
        self.channel = self.mode = self.closing = None
        self.text_flow = None
        self.ready = False
        self.drains = {}
        self.tagged = False
        self.pending_frame = self.tick = self.feedback = None
        self.frame_available = asyncio.Event()
        self.stage_available = asyncio.Event()
        self.changed = asyncio.Event()
        self.pictures = collections.deque(maxlen=72)
        self.sent = {}
        self.target_pending = None
        self.target_frame = 0
        self.response_ms = 0
        # Keep two seconds of raw chunks. Batch-capable workers can consume a
        # burst without changing the units used for pre-injection or phone time.
        self.queue = asyncio.Queue(maxsize=max(2, 2000 // self.step))
        self.catching_up = False
        self.audio_seq = 0
        self.audio_staging = None
        self.arrivals = collections.deque()
        self.first_video = self.last_video = 0
        self.empty_at_start = Vp8Decoder.decode.dive_empty_frames
        self.samples = 0
        self.counts = dict(video=0, audio=0, video_fps=0, calls=0, actions=0, responses=0,
                           model_ms=0, last_ms=0, mean_ms=0, max_queue_ms=0, overruns=0,
                           batched_calls=0, merged_units=0, max_batch=0, backpressure=0,
                           prepared=0, replaced=0, invalid_tags=0, streamed=0, acks=0,
                           staged=0, stage_errors=0, stage_skipped=0,
                           audio_staged=0, audio_stage_errors=0, audio_stage_dropped=0, yielded=0,
                           prep_ms=0, sync_ms=0, last_queue_wait_ms=0,
                           audio_lost=0, video_lost=0, packets_received=0, packets_lost=0)
        self.pc.on('track', self.track)
        self.pc.on('datachannel', self.attach)

        @self.pc.on('connectionstatechange')
        def state():
            if self.pc.connectionState in ('closed','failed','disconnected'):
                self.stop()

    def send(self, **fields):
        ch = self.channel
        if ch is None or ch.readyState != 'open' or ch.bufferedAmount > 65536:
            raise ConnectionError
        ch.send(json.dumps(fields, ensure_ascii=False, separators=(',', ':')))

    def attach(self, channel):
        if (self.channel or channel.label != 'dive' or not channel.ordered
                or channel.maxRetransmits is not None or channel.maxPacketLifeTime is not None):
            channel.close()
            return
        self.channel = channel
        channel.on('close', self.stop)
        channel.on('message', self.message)

    def message(self, raw):
        if self.closing:
            return
        try:
            if not isinstance(raw, str) or len(raw) > (4096 if self.text_flow else 512):
                raise ValueError
            msg = json.loads(raw)
            kind = msg['type']
            if kind == 'idle' and not self.mode:
                return
            if kind == 'stop':
                self.stop()
            elif kind == 'start' and not self.mode and msg['mode'] in ('board','screen','target'):
                self.mode = msg['mode']
                if 'input' in msg:
                    if (self.mode != 'screen' or msg['input'] != 'text' or
                            not callable(self.parent.text_factory)):
                        raise ValueError
                    self.text_flow = self.parent.text_factory(self)
                if 'frame_tag' in msg:
                    if self.mode != 'target' or msg['frame_tag'] != 'rev16':
                        raise ValueError
                    self.tagged = True
                self.drains['prepare'] = asyncio.create_task(self.prepare_frames())
                model = self.parent.model
                if not self.text_flow and getattr(model, 'streaming', False) and callable(getattr(model, 'stage', None)):
                    self.drains['stage'] = asyncio.create_task(self.stage_frames(model))
                if not self.text_flow and self.mode != 'target' and callable(getattr(model, 'stage_audio', None)):
                    self.audio_staging = asyncio.Queue(maxsize=self.queue.maxsize)
                    self.drains['stage_audio'] = asyncio.create_task(self.stage_audio_chunks(model))
                task = asyncio.create_task(self.consume())
                self.parent.jobs.add(task)
                task.add_done_callback(self.parent.jobs.discard)
            elif kind == 'instruction' and self.text_flow and self.ready:
                self.text_flow.instruction(msg['id'], msg['text'])
            elif kind == 'tick' and self.mode:
                rev, at = msg['rev'], msg['at']
                if type(rev) is not int or type(at) is not int or not (0 <= rev < 2**31 and 0 <= at < 2**63):
                    raise ValueError
                if not self.tick or at >= self.tick[1]:
                    self.tick = (rev, at, time.monotonic())
                    if self.text_flow:
                        self.text_flow.revision(rev)
                    self.changed.set()
            elif kind == 'ack' and self.mode:
                seq, rev, applied = msg['seq'], msg['rev'], msg['applied']
                if type(seq) is not int or type(rev) is not int or type(applied) is not bool:
                    raise ValueError
                if self.sent.get(seq) != rev:
                    return
                del self.sent[seq]
                self.counts['acks'] += 1
                self.feedback = dict(type='ack', seq=seq, rev=rev, applied=applied)
                if self.text_flow:
                    if (not applied and msg.get('stale') is True and
                            hasattr(self.text_flow, 'obsolete')):
                        self.text_flow.obsolete(seq, rev)
                    else:
                        self.text_flow.ack(seq, rev, applied)
                if self.target_pending and self.target_pending[0] == seq and not applied:
                    # A miss can be retried on the next picture of the same board.
                    if self.tick and self.tick[0] == rev:
                        self.target_frame = self.counts['video']
                    self.target_pending = None
                self.changed.set()
            else:
                raise ValueError
        except Exception:
            self.stop('控制消息无效')

    def track(self, track):
        if track.kind in self.drains or self.closing:
            track.stop()
            return
        self.drains[track.kind] = asyncio.create_task(self.drain(track))

    @property
    def batch_limit(self):
        if self.mode == 'target' or not getattr(self.parent.model, 'batch_audio', False):
            return 1
        return 3 if self.step == 400 else 2

    async def drain(self, track):
        audio = track.kind == 'audio'
        clock = _MediaClock()
        if audio:
            converter = AudioResampler(format='s16', layout='mono', rate=16000)
            pcm = bytearray()
            size = self.step * 32
        try:
            while not self.closing:
                frame = await track.recv()
                audio_to_text = bool(self.text_flow and callable(getattr(self.text_flow, 'audio', None)))
                if not self.ready or (audio and (self.mode == 'target' or (self.text_flow and not audio_to_text))):
                    continue
                now = time.monotonic()
                media_time = clock.observe(frame, now)
                if not audio:
                    self.counts['video'] += 1
                    self.first_video = self.first_video or now
                    self.last_video = now
                    if self.tagged or (self.tick and now - self.tick[2] < 1.5):
                        if self.pending_frame is not None:
                            self.counts['replaced'] += 1
                        self.pending_frame = (frame, self.counts['video'], self.tick, now, media_time)
                        self.frame_available.set()
                else:
                    for chunk in converter.resample(frame):
                        pcm.extend(bytes(chunk.planes[0])[:chunk.samples * 2])
                        self.samples += chunk.samples
                        self.counts['audio'] = self.samples // 16
                    step_size = 3200 if audio_to_text else size
                    while len(pcm) >= step_size:
                        if audio_to_text:
                            block = bytes(pcm[:step_size])
                            del pcm[:step_size]
                            self.text_flow.audio(block, 16000)
                            continue
                        full = self.queue.full()
                        if full and self.batch_limit == 1:
                            self.counts['overruns'] += 1
                            self.stop('推理积压，请增大音频分片')
                            return
                        # PTS marks the start of a packet. Align the image with
                        # the end of this block, excluding any remaining samples.
                        end = media_time + frame.samples / frame.sample_rate - (len(pcm) - size) / 32000
                        block = bytes(pcm[:size])
                        del pcm[:size]
                        if full:
                            # Backpressure only this track. The video worker,
                            # control channel and model keep making progress.
                            self.counts['backpressure'] += 1
                            await self.queue.put(block)
                            if self.closing:
                                return
                        # The normal FIFO is lossless; a staging miss must not
                        # change the sequence numbers used later by ask().
                        self.audio_seq += 1
                        if self.audio_staging is not None:
                            try:
                                self.audio_staging.put_nowait((self.audio_seq, block))
                            except asyncio.QueueFull:
                                self.counts['audio_stage_dropped'] += 1
                        self.arrivals.append((now, end))
                        if not full:
                            self.queue.put_nowait(block)
                        self.counts['max_queue_ms'] = max(self.counts['max_queue_ms'],
                                                          self.queue.qsize() * self.step)
        except MediaStreamError:
            self.stop()
        except Exception:
            self.stop('接收音视频失败')

    async def stage_audio_chunks(self, model):
        """One writer preserves speech order even while ask is still decoding."""
        while not self.closing:
            seq, block = await self.audio_staging.get()
            if self.closing:
                return
            try:
                await model.stage_audio(self.sid, seq, base64.b64encode(block).decode('ascii'))
                self.counts['audio_staged'] += 1
            except Exception:
                # Every normal turn also carries the corresponding PCM block.
                self.counts['audio_stage_errors'] += 1

    async def prepare_frames(self):
        """One conversion in progress and at most one raw picture waiting."""
        try:
            while not self.closing:
                await self.frame_available.wait()
                self.frame_available.clear()
                if self.closing:
                    return
                frame, number, tick, received, media_time = self.pending_frame
                self.pending_frame = None
                if self.text_flow:
                    # RGB goes directly to the GPU worker. No JPEG round trip
                    # and no audio clock on the text path.
                    image, thumb = await asyncio.to_thread(self.text_flow.prepare, frame)
                    if self.closing:
                        return
                    self.counts['prepared'] += 1
                    self.text_flow.frame(number, tick, received, image, thumb)
                    continue
                jpeg, tag = await asyncio.to_thread(_prepare_picture, frame, self.tagged)
                if self.closing:
                    return
                if not jpeg:
                    self.counts['invalid_tags'] += 1
                    continue
                prepared = time.monotonic()
                if self.mode == 'target':
                    self.pictures.clear()
                else:
                    while self.pictures and prepared - self.pictures[0].received > 3:
                        self.pictures.popleft()
                self.pictures.append(_Picture(number, tick, received, media_time, jpeg, tag, prepared))
                self.counts['prepared'] += 1
                self.stage_available.set()
                self.changed.set()
        except Exception:
            self.stop('接收音视频失败')

    async def stage_frames(self, model):
        """Speculative vision work. Never block media ingestion or a turn on this."""
        next_at = 0
        last_rev = None
        while not self.closing:
            await self.stage_available.wait()
            delay = next_at - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self.stage_available.clear()
            if self.closing:
                return
            if self.batch_limit > 1 and (self.catching_up or self.queue.qsize() >= 2):
                # Skip speculative work only. The time-matched JPEG is always
                # included with the normal request, including during catch-up.
                self.counts['stage_skipped'] += 1
                continue
            picture = self.pictures[-1]
            if self.mode == 'target':
                rev = picture.tag if self.tagged else picture.tick[0]
                if rev == last_rev:
                    continue
                last_rev = rev
            next_at = time.monotonic() + .2
            try:
                await model.stage(self.sid, picture.jpeg)
                self.counts['staged'] += 1
            except Exception:
                # The normal ask path still has the whole picture on a cache miss.
                self.counts['stage_errors'] += 1

    async def next_input(self):
        if self.mode != 'target':
            first = await self.queue.get()
            if self.closing:
                return None
            queued_at, audio_end = self.arrivals.popleft()
            async with asyncio.timeout(2):
                while not self.pictures and not self.closing:
                    self.changed.clear()
                    await self.changed.wait()
            if self.closing:
                return None
            # Never wait for a larger batch. Measure wait from the oldest
            # pending block and pair video to the newest block in the batch.
            blocks = [first]
            while len(blocks) < self.batch_limit and not self.queue.empty():
                blocks.append(self.queue.get_nowait())
                _, audio_end = self.arrivals.popleft()
            # Work queued during a slow decode belongs to the past. Do not
            # replace the scene the speaker saw with the latest picture.
            picture = next((p for p in reversed(self.pictures) if p.media_time <= audio_end),
                           self.pictures[0])
            sync_ms = round((audio_end-picture.media_time)*1000)
            return len(blocks), picture, picture.tick, b''.join(blocks), queued_at, sync_ms

        async with asyncio.timeout(5):
            while not self.closing:
                self.changed.clear()
                if self.pictures and self.tick:
                    picture = self.pictures[-1]
                    rev = self.tick[0]
                    matches = (picture.tag == (rev & 65535) if self.tagged
                               else picture.tick and picture.tick[0] == rev)
                    # No wait for 400 ms of silence. A new revision unblocks
                    # immediately. A lost acknowledgement must not stall retries.
                    pending = self.target_pending
                    waiting = (pending and pending[1] == rev and time.monotonic()-pending[2] < .8)
                    if matches and picture.number > self.target_frame and not waiting:
                        self.target_frame = picture.number
                        tick = picture.tick if picture.tick and picture.tick[0] == rev else self.tick
                        return 1, picture, tick, b'', picture.prepared, 0
                await self.changed.wait()
        return None

    async def infer(self, seq, picture, tick, pcm, queued_at, sync_ms):
        model = self.parent.model
        rev, at, tick_time = tick
        start = time.monotonic()
        stale = start - picture.received > 1.5 or start - tick_time > 2
        if start - picture.received > 5 or start - tick_time > 5:
            self.stop('画面或同步消息中断')
            return
        waited = max(0, round((start-queued_at)*1000))
        prep_ms = round((picture.prepared-picture.received)*1000)
        self.counts.update(last_queue_wait_ms=waited, prep_ms=prep_ms, sync_ms=sync_ms)
        emitted = False

        def emit(result, early=False):
            nonlocal emitted
            if emitted or self.closing:
                return
            if early and not isinstance(result, dict):
                return
            action = _action(result.get('action'), self.mode)
            if early and (result.get('phase') != 'ready' or action == 'WAIT'):
                return
            if stale and action != 'STOP':
                action = 'WAIT'
            emitted = True
            now = time.monotonic()
            elapsed = round((now-start)*1000) if model else 0
            if action not in ('WAIT', 'STOP'):
                self.sent[seq] = rev
                if len(self.sent) > 16:
                    del self.sent[next(iter(self.sent))]
                if self.mode == 'target':
                    self.target_pending = (seq, rev, now)
            self.response_ms += elapsed
            responses = self.counts['responses'] + 1
            self.counts.update(last_ms=elapsed, mean_ms=round(self.response_ms/responses), responses=responses)
            self.counts['actions'] += action != 'WAIT'
            self.counts['streamed'] += early
            try:
                self.send(type='action', seq=seq, rev=rev, at=at, action=action, ms=elapsed,
                          video=self.counts['video'], audio=self.counts['audio'], phase=result.get('phase',''),
                          queue_ms=waited, prep_ms=prep_ms, sync_ms=sync_ms, frame_id=picture.number,
                          streamed=early)
            except ConnectionError:
                self.stop()

        if not model:
            emit({})
            return
        fields = dict(jpeg=picture.jpeg, pcm=base64.b64encode(pcm).decode('ascii'))
        if getattr(model, 'streaming', False):
            loop, owner = asyncio.get_running_loop(), threading.get_ident()

            def on_event(event):
                if threading.get_ident() == owner:
                    emit(event, True)
                else:
                    loop.call_soon_threadsafe(emit, event, True)

            fields.update(rev=rev, feedback=self.feedback, on_event=on_event)
            self.feedback = None
        self.counts['calls'] += 1
        result = await model.ask(self.sid, seq, **fields)
        self.counts['yielded'] += result.get('yielded') is True
        ms = result.get('ms')
        if type(ms) is int and 0 <= ms <= 60000:
            self.counts['model_ms'] = ms
        emit(result)

    async def consume(self):
        model = self.parent.model
        # A closed session drains at most the single request already in flight.
        # Hold the lock through seq=-1, even if a new peer has already negotiated.
        async with self.parent.serial:
            if self.closing:
                return
            try:
                if self.text_flow:
                    self.ready = True
                    # step is retained solely for the older Android handshake.
                    self.send(type='ready', input='text', step=self.step)
                    await self.text_flow.run()
                    return
                if model:
                    init = await model.ask(self.sid, 0, mode=self.mode, step=self.step)
                    if init.get('ready') is not True or init.get('step') != self.step:
                        raise ValueError
                if self.closing:
                    return
                self.ready = True
                self.send(type='ready', step=self.step)
                seq = 0
                while not self.closing:
                    inputs = await self.next_input()
                    if inputs is None or self.closing:
                        break
                    units, *request = inputs
                    seq += units
                    self.catching_up = units > 1
                    self.counts['max_batch'] = max(self.counts['max_batch'], units)
                    self.counts['batched_calls'] += self.catching_up
                    self.counts['merged_units'] += units - 1
                    await self.infer(seq, *request)
                    self.catching_up = False
                    if not self.closing and self.counts['responses'] % 10 == 1:
                        await self.rtp()
            except TimeoutError:
                self.stop('等待模型或画面超时')
            except Exception as exc:
                self.counts['error_kind'] = type(exc).__name__
                self.stop('模型连接或推理失败')
            finally:
                if not self.text_flow and model and not getattr(model, 'broken', False):
                    with contextlib.suppress(Exception):
                        await model.ask(self.sid, -1)

    async def rtp(self):
        with contextlib.suppress(Exception):
            report = await self.pc.getStats()
            received = 0
            lost = {'video':0, 'audio':0}
            for stat in report.values():
                if stat.type == 'inbound-rtp' and stat.kind in lost:
                    received += stat.packetsReceived
                    lost[stat.kind] += max(0, stat.packetsLost)
            self.counts.update(packets_received=received, packets_lost=sum(lost.values()),
                               video_lost=lost['video'], audio_lost=lost['audio'])

    def stats(self):
        span = self.last_video - self.first_video
        return dict(self.counts, video_fps=round((self.counts['video']-1)/span,2) if span > 0 else 0,
                    ice_state=self.pc.iceConnectionState, stun_enabled=self.stun_enabled,
                    local_udp=self.local_udp.copy(), remote_udp=self.remote_udp.copy(),
                    video_empty=Vp8Decoder.decode.dive_empty_frames - self.empty_at_start,
                    queue_ms=self.queue.qsize() * self.step if self.ready else 0)

    def stop(self, reason=None):
        if not self.closing:
            self.ready = False
            if self.text_flow:
                self.text_flow.stop()
            if reason:
                with contextlib.suppress(Exception):
                    self.send(type='error',reason=reason)
            self.closing = asyncio.create_task(self.close(bool(reason)))
            self.pending_frame = self.tick = self.feedback = None
            self.pictures.clear()
            self.arrivals.clear()
            if self.audio_staging is not None:
                while not self.audio_staging.empty():
                    self.audio_staging.get_nowait()
            self.changed.set()
            while not self.queue.empty():
                self.queue.get_nowait()
            self.queue.put_nowait(None)
        return self.closing

    async def close(self, flush):
        for task in self.drains.values():
            task.cancel()
        await asyncio.gather(*self.drains.values(), return_exceptions=True)
        if flush:
            await asyncio.sleep(.08)
        await self.rtp()
        await self.pc.close()


class Backend:
    """All methods run on one event loop. Provide the resident Colab adapter or None for transport tests."""
    def __init__(self, engine, step=400, stun=None, *, text_factory=None):
        if type(step) is not int or step not in (400, 500, 1000):
            raise ValueError('step must be 400, 500 or 1000')
        self.model = engine
        self.text_factory = text_factory
        self.step, self.stun = step, stun
        self.serial, self.signaling = asyncio.Lock(), asyncio.Lock()
        self.session = None
        self.started = False
        self.jobs = set()

    async def start(self):
        async with self.signaling:
            if not self.started:
                if self.model:
                    await self.model.start()
                self.started = True

    async def _new(self, *, use_stun=True):
        if not self.started:
            raise RuntimeError('call start first')
        if self.session:
            await self.session.stop()
        self.session = _Session(self, use_stun=use_stun)
        return self.session

    async def answer(self, offer_sdp: str, *, use_stun=True) -> str:
        async with self.signaling:
            s = await self._new(use_stun=use_stun)
            try:
                await s.pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type='offer'))
                s.remote_udp = _udp_candidate_counts(offer_sdp)
                await s.pc.setLocalDescription(await s.pc.createAnswer())
                answer = s.pc.localDescription.sdp
                s.local_udp = _udp_candidate_counts(answer)
                return answer
            except Exception:
                await s.stop()
                raise ValueError('无法建立媒体连接') from None

    async def offer(self) -> str:
        async with self.signaling:
            s = await self._new()
            try:
                s.attach(s.pc.createDataChannel('dive', ordered=True))
                await s.pc.setLocalDescription(await s.pc.createOffer())
                offer = s.pc.localDescription.sdp
                s.local_udp = _udp_candidate_counts(offer)
                return offer
            except Exception:
                await s.stop()
                raise ValueError('无法创建媒体连接') from None

    async def accept(self, sdp: str):
        async with self.signaling:
            s = self.session
            if not s or s.closing or s.pc.signalingState != 'have-local-offer':
                raise RuntimeError('没有待确认的连接')
            try:
                await s.pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type='answer'))
                s.remote_udp = _udp_candidate_counts(sdp)
            except Exception:
                await s.stop()
                raise ValueError('无法确认媒体连接') from None

    def stats(self):
        return self.session.stats() if self.session else {}

    async def close(self):
        async with self.signaling:
            if self.session:
                await self.session.stop()
            if self.jobs:
                _, pending = await asyncio.wait(self.jobs, timeout=2)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            if self.model:
                await self.model.close()
            self.started = False
