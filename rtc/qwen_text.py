"""Text + live video over Dive's ordered WebRTC channel, running in Colab.

An observation is immutable while an action is being decoded. A new observation
can prefill the next visual prefix concurrently. Only an acknowledged action
enters the model's history. No goal, action arguments or image is logged.
"""
import asyncio
import time
from dataclasses import dataclass

from PIL import Image, ImageChops


@dataclass
class View:
    number: int
    tick: tuple
    received: float
    image: Image.Image
    thumb: Image.Image
    version: int


def difference(a, b):
    if a.size != b.size:
        return 1.
    r, g, blue = ImageChops.difference(a, b).split()
    hist = ImageChops.lighter(ImageChops.lighter(r, g), blue).histogram()
    return sum(hist[24:]) / (a.width * a.height)


class TextFlow:
    def __init__(self, session, client):
        self.s, self.client, self.stats = session, client, session.counts
        self.stats.update(text_mode=True, instructions=0, decisions=0, superseded=0,
                          stale=0, prefilled=0, cache_hits=0, stage_overlap=0,
                          decode_updates=0, accepted=0, rejected=0, vision_ms=0,
                          latest_goal_ms=0, last_ack_ms=0, active_iid=0, waits=0)
        self.changed, self.visual = asyncio.Event(), asyncio.Event()
        self.running = True
        self.iid = self.seq = self.version = self.rev = 0
        self.current = self.decode = self.target = self.pending = self.barrier = None
        self.history = []
        self.goal, self.phase = '', 'idle'
        self.checked = None
        self.stability = 0
        self.started = self.last_send = time.monotonic()

    @staticmethod
    def prepare(frame):
        image = frame.to_image().convert('RGB')
        if image.width * image.height > 1048576:
            image.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
        return image, image.resize((90, 160), Image.Resampling.BILINEAR)

    def _cancel(self):
        if self.decode and not self.decode.done():
            self.stats['superseded'] += 1
            self.decode.cancel()
        self.changed.set()

    def stop(self):
        self.running = False
        self._cancel()
        self.visual.set()
        self.goal = ''
        self.history.clear()
        self.pending = self.current = self.target = self.barrier = None

    def instruction(self, iid, text):
        if (type(iid) is not int or not 0 < iid < 2**31 or not isinstance(text, str)
                or len(text) > 500 or '\x00' in text):
            raise ValueError('invalid text request')
        if iid <= self.iid:
            return
        self._cancel()
        self.iid, self.goal = iid, text.strip()
        self.stats['active_iid'] = iid
        self.stats['instructions'] += bool(self.goal)
        self.history.clear()
        self.pending = self.checked = self.barrier = None
        self.s.sent.clear()
        self.submitted = time.monotonic()
        self.phase = 'decoding' if self.goal else 'idle'

    def revision(self, rev):
        if rev != self.rev:
            self.rev = rev
            self._cancel()

    def frame(self, number, tick, received, image, thumb):
        if not self.running or tick[0] != self.rev:
            return
        old = self.current
        delta = difference(old.thumb, thumb) if old and old.image.size == image.size else 1
        if delta >= .0015:
            self.version += 1
            self.visual.set()
        else:
            # Use the representative image for this visual revision. Preserve
            # the latest transport timestamp even on a static screen.
            image, thumb = old.image, old.thumb
        if self.decode and not self.decode.done():
            self.stats['decode_updates'] += 1
        self.stability = self.stability + 1 if old and old.tick[0] == tick[0] and delta < .006 else 1
        self.current = View(number, tick, received, image, thumb, self.version)
        if self.target is None or received - self.target.received > 5:
            self.visual.set()
        self.changed.set()

    async def _stage(self):
        while self.running:
            await self.visual.wait()
            self.visual.clear()
            if not self.running:
                break
            view = self.target = self.current
            if self.decode and not self.decode.done():
                self.stats['stage_overlap'] += 1
            metrics = self.client.metrics
            prior = metrics.get('stage_prefills', 0)
            try:
                self.stats['staged'] += int(await self.client.stage(view.image))
                self.stats['prefilled'] += metrics.get('stage_prefills', 0) - prior
                self.stats['vision_ms'] = metrics.get('stage_ms', 0)
            except Exception:
                # decide() uses the full current image on any cache miss.
                self.stats['stage_errors'] += 1

    def _send(self, view, action='WAIT', ms=0):
        self.seq += 1
        rev, at, _ = view.tick
        emit = action != 'WAIT'
        now = self.last_send = time.monotonic()
        self.s.send(type='action', iid=self.iid, seq=self.seq, rev=rev, at=at,
                    action=action, phase='ready' if emit else self.phase, ms=ms,
                    video=self.stats['video'], audio=0, frame_id=view.number, streamed=emit)
        self.stats['responses'] += 1
        if emit:
            self.stats['actions'] += 1
            self.stats['streamed'] += 1
            self.stats['latest_goal_ms'] = round((now-self.submitted)*1000)
            self.stats['last_ms'] = ms
        return self.seq

    def ack(self, seq, rev, applied):
        if not self.pending or (seq, rev) != self.pending[:2]:
            return
        _, _, action, more, before, sent_at = self.pending
        self.pending = None
        self.stats['last_ack_ms'] = round((time.monotonic()-sent_at)*1000)
        self.stats['accepted' if applied else 'rejected'] += 1
        if applied and more:
            self.history.append(action)
            self.barrier = (before, time.monotonic())
            self.phase = 'observing'
        else:
            self.goal, self.phase = '', 'idle'
            self.history.clear()
        self.changed.set()

    def _candidate(self):
        v = self.current
        if (not self.goal or not v or self.pending or v.tick[0] != self.rev
                or time.monotonic()-v.received > 1.5):
            return None
        if self.barrier:
            before, ack_at = self.barrier
            # Wait for the new revision AND an actual post-ACK observation.
            # Never dispatch another action from an image of the previous page.
            if (v.tick[0] <= before.tick[0] or v.received <= ack_at or self.stability < 2
                    or difference(before.thumb, v.thumb) < .0015):
                return None
            self.barrier = None
        signature = (self.iid, self.rev, v.version, len(self.history))
        if self.checked == signature:
            return None
        self.checked = signature
        return v

    async def _act(self, v):
        iid = self.iid
        t = time.monotonic()
        self.phase = 'decoding'
        self.stats['calls'] += 1
        hits = self.client.metrics.get('cache_hits', 0)
        action, more = await self.client.decide(v.image, self.goal, list(self.history))
        ms = round((time.monotonic()-t)*1000)
        self.stats['decisions'] += 1
        self.stats['model_ms'] = ms
        self.stats['cache_hits'] += self.client.metrics.get('cache_hits', 0) - hits
        if not self.running or iid != self.iid or self.rev != v.tick[0]:
            return
        # New video is allowed to arrive while tokens are being generated.
        # Replan instead of applying coordinates from a materially different UI.
        if (time.monotonic() - v.received > 1.65 or
                difference(v.thumb, self.current.thumb) > .06):
            self.stats['stale'] += 1
            self.checked = None
            self.changed.set()
            return
        if action != 'STOP' and not (isinstance(action, str) and action.startswith('TAP:')
                and 4 < len(action) <= 1004 and all(ord(c) >= 32 and ord(c) != 127 for c in action)):
            self.stats['waits'] += 1
            self.phase = 'unclear'
            return
        seq = self._send(v, action, ms)
        if action == 'STOP':
            self.goal = ''
        else:
            self.s.sent[seq] = v.tick[0]
            self.pending = (seq, self.rev, action, more, v, self.last_send)
            self.phase = 'observing'

    async def _pulse(self):
        while self.running:
            now = time.monotonic()
            v = self.current
            if now-(v.received if v else self.started) > 7:
                self.s.stop('画面或同步消息中断')
                return
            if ((self.pending and now-self.pending[-1] > 4) or
                    (self.barrier and now-self.barrier[1] > 5)):
                self.s.sent.clear()
                self.pending = self.barrier = None
                self.history.clear()
                self.goal, self.phase = '', 'unclear'
                self.stats['feedback_timeouts'] = self.stats.get('feedback_timeouts', 0) + 1
            if v and v.tick[0] == self.rev and now-self.last_send > .8:
                self._send(v)
            await asyncio.sleep(.2)

    async def run(self):
        # Decode owns no audio or video ingestion locks. Only a complete action
        # is put on SCTP. Output sequence numbers are independent of frame rate.
        stage = asyncio.create_task(self._stage())
        pulse = asyncio.create_task(self._pulse())
        def wake(_):
            self.changed.set()
        for task in (stage, pulse):
            task.add_done_callback(wake)
        try:
            while self.running:
                await self.changed.wait()
                self.changed.clear()
                if not self.running:
                    break
                for task in (stage, pulse):
                    if task.done():
                        task.result()
                        return
                v = self._candidate()
                if v:
                    self.decode = asyncio.create_task(self._act(v))
                    try:
                        await self.decode
                    except asyncio.CancelledError:
                        if asyncio.current_task().cancelling():
                            raise
                    finally:
                        self.decode = None
        finally:
            self.stop()
            stage.cancel()
            pulse.cancel()
            await asyncio.gather(stage, pulse, return_exceptions=True)
