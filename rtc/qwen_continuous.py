"""Video-only WebRTC receiver. One full-duplex local Colab stream per goal."""
import asyncio
import collections
import json
import struct
import time
from dataclasses import dataclass

from PIL import Image, ImageChops


class ContextClient:
    def __init__(self, path):
        self.path = str(path)

    async def open(self, iid, goal):
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(self.path), 4)
        stream = _Channel(reader, writer)
        try:
            await stream.send(dict(op='open', iid=iid, goal=goal))
            return stream
        except BaseException:
            await stream.close()
            raise


class _Channel:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    async def send(self, message, image=None, payload=b''):
        if image is not None:
            message = dict(message, size=image.size)
            payload = image.tobytes()
        data = json.dumps(message, ensure_ascii=False).encode()
        self.writer.write(struct.pack('!II', len(data), len(payload)) + data)
        if payload:
            self.writer.write(payload)
        await asyncio.wait_for(self.writer.drain(), 4)

    async def recv(self):
        line = await self.reader.readline()
        if not line:
            raise ConnectionError('continuous worker disconnected')
        event = json.loads(line)
        if 'error' in event:
            raise RuntimeError(event['error'])
        return event

    async def close(self):
        self.writer.transport.abort()


@dataclass
class _View:
    number: int
    tick: tuple
    received: float
    image: Image.Image
    thumb: Image.Image
    version: int


def _difference(a, b):
    if a.size != b.size:
        return 1.
    r, g, blue = ImageChops.difference(a, b).split()
    hist = ImageChops.lighter(ImageChops.lighter(r, g), blue).histogram()
    return sum(hist[24:]) / (a.width * a.height)


_METRICS = ('ctx', 'injections', 'prev_seq', 'pre_ack_frames', 'pre_ack_tokens',
            'during_decode', 'context_rollovers', 'first_token_ms', 'ctx_tokens',
            'decode_tokens', 'pre_ack_candidates', 'skipped_frames',
            'audio_chunks', 'aborts')


class ContinuousFlow:
    """Only dispatch waits for a receipt. Video and GPU input never take that lock."""
    def __init__(self, session, client):
        self.s, self.client, self.stats = session, client, session.counts
        self.stats.update(text_mode=True, continuous=True, instructions=0, decisions=0,
                          accepted=0, rejected=0, stale=0, superseded=0, waits=0,
                          active_iid=0, last_ack_ms=0, latest_goal_ms=0)
        self.running, self.goal, self.phase = True, '', 'idle'
        self.epoch = self.iid = self.seq = self.version = self.rev = 0
        self.current = self.pending = self.candidate = self.previous = None
        self.recent = collections.deque(maxlen=4)
        self.scene = 0
        self.changed = asyncio.Event()
        self.controls, self.views, self.proof = collections.deque(), {}, {}
        self.caption = self._sent_caption = ''
        self.started = self.last_send = time.monotonic()

    @staticmethod
    def prepare(frame):
        image = frame.to_image().convert('RGB')
        if image.width * image.height > 1048576:
            image.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
        return image, image.resize((90, 160), Image.Resampling.BILINEAR)

    def _allow_same_view(self, event):
        return False

    def _record_dispatch(self, event):
        pass

    def _on_reject(self, seq):
        self._finish('unclear')

    def _on_feedback_timeout(self):
        self._finish('unclear')

    def _finish(self, phase='idle'):
        self.goal, self.phase = '', phase
        self.caption = self._sent_caption = ''
        self.pending = self.candidate = self.previous = None
        self.controls.clear()
        self.views.clear()
        self.s.sent.clear()
        self.changed.set()

    def stop(self):
        self.running, self.current = False, None
        self.recent.clear()
        self._finish()

    def instruction(self, iid, text):
        if (type(iid) is not int or not 0 < iid < 2**31 or not isinstance(text, str)
                or len(text) > 500 or '\x00' in text):
            raise ValueError('invalid text request')
        if iid <= self.iid:
            return
        self.stats['superseded'] += bool(self.goal)
        self._finish()
        self.epoch = 0
        self.iid, self.goal, self.proof = iid, text.strip(), {}
        self.stats['active_iid'] = iid
        self.stats['instructions'] += bool(self.goal)
        self.submitted = time.monotonic()
        if self.goal:
            self.phase = 'decoding'

    def revision(self, rev):
        # Revisions change the dispatch target. Keep the streaming decoder alive.
        self.rev = rev
        self.changed.set()

    def frame(self, number, tick, received, image, thumb):
        if not self.running or tick[0] != self.rev:
            return
        old = self.current
        transition = not old or old.image.size != image.size or old.tick[0] != self.rev
        delta = 1. if transition else _difference(old.thumb, thumb)
        if delta >= .0015:
            if transition or delta >= .02:
                self.recent.clear()
            # A blinking caret or alternating loading bar still reaches vision.
            # Its repeated phases do not each need a fresh request after WAIT.
            repeated = any(_difference(t, thumb) < .0015 for t in self.recent)
            if not repeated:
                self.scene += 1
                self.recent.append(thumb)
            self.version += 1
        else:
            image, thumb = old.image, old.thumb
        self.current = _View(number, tick, received, image, thumb, self.version)
        self.changed.set()

    def obsolete(self, seq, rev):
        # The phone explicitly skipped dispatch before touching the UI.
        # Never replay a partially applied or otherwise rejected action.
        if not self.pending or self.pending[:2] != (seq, rev):
            return
        self.stats['stale'] += 1
        self.pending = self.previous = self.candidate = None
        self.epoch += 1
        self.controls.append(dict(op='retry', seq=seq))
        self.changed.set()

    def ack(self, seq, rev, applied):
        if not self.pending or self.pending[:2] != (seq, rev):
            return
        _, _, more, sent_at = self.pending
        self.pending = None
        self.stats['last_ack_ms'] = round(1000 * (time.monotonic() - sent_at))
        self.stats['accepted' if applied else 'rejected'] += 1
        if not applied:
            self._on_reject(seq)
            return
        if not more or not self.goal:
            self._finish('idle')
            return
        self.controls.append(dict(op='ack', seq=seq, applied=True, ack_at=time.monotonic()))
        self.changed.set()

    def _send(self, v, action='WAIT', ms=0):
        self.seq += 1
        self.last_send = time.monotonic()
        emit = action != 'WAIT'
        self._sent_caption = self.caption
        self.s.send(type='action', iid=self.iid, seq=self.seq, rev=v.tick[0], at=v.tick[1],
                    action=action, phase='ready' if emit else self.phase, ms=ms,
                    caption=self.caption,
                    video=self.stats['video'], audio=self.stats['audio'], frame_id=v.number,
                    streamed=emit, **self.proof)
        self.stats['responses'] += 1
        if emit:
            self.stats['actions'] += 1
            self.stats['streamed'] += 1
            self.stats['latest_goal_ms'] = round((self.last_send-self.submitted)*1000)
            self.stats['last_ms'] = ms
        return self.seq

    def _dispatch(self):
        if not self.candidate:
            return
        event, v = self.candidate
        now, current = time.monotonic(), self.current
        if (not v or not current or v.tick[0] != self.rev or current.tick[0] != self.rev
                or now-current.received > 1.5 or _difference(v.thumb, current.thumb) > .025
                or (self.previous and not self._allow_same_view(event) and (
                    v.tick[0] <= self.previous.tick[0]
                    or _difference(self.previous.thumb, v.thumb) < .0015))):
            self.stats['stale'] += 1
            self.candidate = None
            self.controls.append(dict(op='stale', frame_id=event['frame_id']))
            return
        if self.pending:
            return
        self.candidate = None
        action = event['action']
        if action != 'STOP' and not (isinstance(action, str) and action.startswith('TAP:')
                and 4 < len(action) <= 1004 and action.isprintable()):
            self._finish('unclear')
            return
        # An identical static page can have a newer tick while a candidate waits.
        v = _View(v.number, current.tick, v.received, v.image, v.thumb, v.version)
        seq = self._send(v, action, event['ms'])
        self._record_dispatch(event)
        if action == 'STOP':
            self._finish()
            return
        self.s.sent[seq] = self.rev
        self.previous = v
        self.pending = (seq, self.rev, event['more'], self.last_send)
        self.controls.append(dict(op='sent', seq=seq, frame_id=v.number, sent_at=self.last_send))
        self.phase = 'observing'

    async def _receive(self, channel, iid):
        while self.running and iid == self.iid and self.goal:
            event = await channel.recv()
            if not self.running or iid != self.iid or not self.goal:
                return
            if event.get('epoch', self.epoch) != self.epoch:
                # An earlier speculative decode can finish while a negative
                # receipt travels through the duplex stream.
                continue
            self.proof.update({k: event[k] for k in _METRICS if type(event.get(k)) is int})
            self.stats.update(self.proof)
            cap = event.get('caption')
            if isinstance(cap, str) and cap.strip():
                self.caption = cap.strip()[:120]
            if event['op'] == 'candidate':
                self.stats['decisions'] += 1
                self.candidate = event, self.views.get(event['frame_id'])
            elif event['op'] == 'limit':
                self.stats['context_limit'] = self.stats.get('context_limit', 0)+1
                self._finish('unclear')
                return
            elif event['op'] == 'done':
                # A completion prediction can beat the final phone receipt.
                # Keep that receipt attributable even after releasing the KV.
                self.goal = ''
                self.views.clear()
                self.previous = self.candidate = None
                self.phase = 'observing' if self.pending else 'idle'
                self.changed.set()
                return
            elif event['op'] == 'wait':
                self.stats['waits'] += 1
                self.phase = 'observing'
            self.changed.set()

    async def _task(self, iid):
        channel = await self.client.open(iid, self.goal)
        receive = asyncio.create_task(self._receive(channel, iid))
        receive.add_done_callback(lambda task: self.changed.set())
        version = -1
        try:
            while self.running and iid == self.iid and self.goal:
                self.changed.clear()
                if receive.done():
                    receive.result()
                    return
                self._dispatch()
                while self.controls and iid == self.iid:
                    await channel.send(self.controls.popleft())
                v = self.current
                if v and v.tick[0] == self.rev and self.caption != self._sent_caption:
                    self._send(v)
                if (v and v.tick[0] == self.rev and v.version != version
                        and self.goal and iid == self.iid):
                    version = v.version
                    # Retain only thumbnails for validating delayed candidates.
                    self.views[v.number] = _View(v.number, v.tick, v.received, None, v.thumb, version)
                    if len(self.views) > 48:
                        del self.views[next(iter(self.views))]
                    await channel.send(dict(op='frame', frame_id=v.number, rev=self.rev,
                                            version=version, scene=self.scene), v.image)
                    self.stats['staged'] += 1
                await self.changed.wait()
        finally:
            receive.cancel()
            await channel.close()
            await asyncio.gather(receive, return_exceptions=True)

    async def _pulse(self):
        while self.running:
            now, v = time.monotonic(), self.current
            if now-(v.received if v else self.started) > 7:
                self.s.stop('画面或同步消息中断')
                return
            if self.pending and now-self.pending[-1] > 4:
                self.stats['feedback_timeouts'] = self.stats.get('feedback_timeouts', 0)+1
                self._on_feedback_timeout()
            if v and v.tick[0] == self.rev and (
                    now - self.last_send > .8 or self.caption != self._sent_caption):
                self._send(v)
            await asyncio.sleep(.15)

    async def run(self):
        pulse = asyncio.create_task(self._pulse())
        try:
            while self.running:
                if self.goal:
                    await self._task(self.iid)
                else:
                    self.changed.clear()
                    await self.changed.wait()
        finally:
            self.stop()
            pulse.cancel()
            await asyncio.gather(pulse, return_exceptions=True)


class OmniContinuousFlow(ContinuousFlow):
    """Audio+Video WebRTC receiver. Streams 16 kHz PCM chunks alongside frames."""

    def __init__(self, session, client):
        super().__init__(session, client)
        self.audio_chunks = collections.deque(maxlen=64)
        self._last_audio_chunks = 0

    def _allow_same_view(self, event):
        return int(event.get('audio_chunks', 0) or 0) > self._last_audio_chunks

    def _record_dispatch(self, event):
        self._last_audio_chunks = max(
            self._last_audio_chunks, int(event.get('audio_chunks', 0) or 0)
        )

    def _on_reject(self, seq):
        self.previous = self.candidate = None
        self.epoch += 1
        self.phase = 'observing'
        self.caption = '⚠️ 未找到该按钮，请继续说或换个说法'
        self.controls.append(dict(op='retry', seq=seq))
        self.changed.set()

    def _on_feedback_timeout(self):
        self.pending = self.previous = self.candidate = None
        self.epoch += 1
        self.phase = 'observing'
        self.controls.append(dict(op='retry', seq=0))
        self.changed.set()

    def _finish(self, phase='idle'):
        self._last_audio_chunks = 0
        if hasattr(self, 'audio_chunks'):
            self.audio_chunks.clear()
        super()._finish(phase)

    def audio(self, pcm, sr=16000):
        if not self.running or not self.goal or not pcm:
            return
        self.audio_chunks.append((pcm, sr))
        self.changed.set()

    async def _task(self, iid):
        channel = await self.client.open(iid, self.goal)
        receive = asyncio.create_task(self._receive(channel, iid))
        receive.add_done_callback(lambda task: self.changed.set())
        version = -1
        try:
            while self.running and iid == self.iid and self.goal:
                self.changed.clear()
                if receive.done():
                    receive.result()
                    return
                self._dispatch()
                while self.controls and iid == self.iid:
                    await channel.send(self.controls.popleft())
                while self.audio_chunks and self.goal and iid == self.iid:
                    pcm, sr = self.audio_chunks.popleft()
                    await channel.send(dict(op='audio', sr=sr), payload=pcm)
                    self.stats['audio_staged'] += 1
                v = self.current
                if v and v.tick[0] == self.rev and self.caption != self._sent_caption:
                    self._send(v)
                if (v and v.tick[0] == self.rev and v.version != version
                        and self.goal and iid == self.iid):
                    version = v.version
                    self.views[v.number] = _View(v.number, v.tick, v.received, None, v.thumb, version)
                    if len(self.views) > 48:
                        del self.views[next(iter(self.views))]
                    await channel.send(dict(op='frame', frame_id=v.number, rev=self.rev,
                                            version=version, scene=self.scene), v.image)
                    self.stats['staged'] += 1
                await self.changed.wait()
        finally:
            receive.cancel()
            await channel.close()
            await asyncio.gather(receive, return_exceptions=True)
