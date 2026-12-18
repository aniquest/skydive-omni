"""Drive screen actions using a Colab model, with the existing Dive RTC protocol.

ActionEngine(infer, transcribe, decide) keeps the original board/target paths.
await decide(rgb, instruction, previous_actions) returns a wire action string
or (action, more: bool). History contains only actions acknowledged as applied.
"""
import asyncio
import base64
import time

from PIL import Image, ImageChops

if 'LiveEngine' not in globals():
    from qwen_live import LiveEngine
if '_Speech' not in globals() or '_qwen_rgb' not in globals():
    from qwen_peer import _Speech, _qwen_rgb


def _screen_picture(jpeg):
    image = _qwen_rgb(jpeg)
    return image, image.resize((72, 120), Image.Resampling.BILINEAR)


def _changed_fraction(a, b):
    """Fraction of thumbnail cells with a substantial change on any channel."""
    r, g, b = ImageChops.difference(a, b).split()
    histogram = ImageChops.lighter(ImageChops.lighter(r, g), b).histogram()
    return sum(histogram[24:]) / (a.width * a.height)


def _wire_action(answer):
    if isinstance(answer, (list, tuple)) and len(answer) == 2 and type(answer[1]) is bool:
        action, more = answer
    else:
        action, more = answer, False
    if isinstance(action, str):
        if action == 'STOP':
            return action, False
        if (action.startswith('TAP:') and 4 < len(action) <= 1004 and
                all(ord(c) >= 32 and ord(c) != 127 for c in action)):
            return action, more
    return 'WAIT', False


class ActionEngine(LiveEngine):
    # The original backend includes rev and feedback only for streaming workers.
    streaming = True

    def __init__(self, infer, transcribe, decide, task=''):
        super().__init__(infer, transcribe, task)
        self.decide = decide
        self._reset(None)

    def _forget(self):
        self.instruction = ''
        self.history = []
        self.pending = self.before = self.candidate = self.source = None

    def _reset(self, sid):
        self._forget()
        self.sid = sid
        self.last_seq = self.interrupt_seq = 0
        self.monitor = _Speech() if sid is not None else None

    async def close(self):
        self._reset(None)
        await super().close()

    async def stage_audio(self, sid, seq, pcm):
        # Audio keeps arriving while the serial ask() is in ASR / inference.
        # Observe it only for interruption. ask() owns transcription and ordering.
        if self.mode == 'screen' and sid == self.sid and self.monitor:
            finished = list(self.monitor.push(base64.b64decode(pcm, validate=True)))
            if finished or self.monitor.voiced >= 6:
                self.interrupt_seq = seq

    def _acknowledged(self, feedback):
        if self.pending is None or not isinstance(feedback, dict):
            return False
        seq, rev, action = self.pending
        if (feedback.get('type') != 'ack' or feedback.get('seq') != seq or
                feedback.get('rev') != rev):
            return False
        if feedback.get('applied') is not True:
            self.metrics['action_rejects'] += 1
            self._forget()
            return False
        self.metrics['action_acks'] += 1
        self.history.append(action)
        self.pending = None
        return True

    async def _next_picture(self, rev, fields):
        if self.pending and not self._acknowledged(fields.get('feedback')):
            return None
        if rev <= self.sent_rev:
            return None
        jpeg = fields['jpeg']
        # backend._Session can select the exact same _Picture on adjacent
        # audio turns. It passes that JPEG by reference, without re-encoding.
        if jpeg is self.source:
            return None
        self.source = jpeg
        image, thumb = await asyncio.to_thread(_screen_picture, jpeg)
        if _changed_fraction(self.before, thumb) < .0015:
            self.candidate = None
            return None
        # Require a second independent observation. Ignore minor changes
        # such as a cursor blink or status bar clock during this interval.
        if self.candidate is None or _changed_fraction(self.candidate, thumb) > .006:
            self.candidate = thumb
            return None
        return image, thumb

    async def ask(self, sid, seq, **fields):
        if seq <= 0:
            self._reset(sid if seq == 0 and fields.get('mode') == 'screen' else None)
            reply = await super().ask(sid, seq, **fields)
            if self.sid is not None:
                self.metrics.update(action_acks=0, action_rejects=0, interrupted=0)
            return reply
        if self.mode != 'screen':
            return await super().ask(sid, seq, **fields)

        wait = dict(action='WAIT', phase='listening')
        if sid != self.sid or seq <= self.last_seq:
            return wait
        self.last_seq = seq
        rev = fields['rev']
        spoken = []
        if self.speech:
            spoken = list(self.speech.push(base64.b64decode(fields['pcm'], validate=True)))
        if spoken or (self.speech and self.speech.voiced >= 6):
            self._forget()
            self.task = ''
        if self.interrupt_seq > seq or (self.speech and self.speech.voiced >= 6):
            return wait

        if spoken:
            # A single input can contain multiple batched audio blocks.
            # Only the newest complete request can still describe this frame.
            t = time.monotonic()
            text = await asyncio.wait_for(self.transcribe(spoken[-1]), 7)
            self.metrics['asr_calls'] += 1
            self.metrics['asr_ms'] = round((time.monotonic() - t) * 1000)
            self.task = (text or '').strip()

        if self.task:
            self._forget()
            self.instruction, self.task = self.task, ''
            image, thumb = await asyncio.to_thread(_screen_picture, fields['jpeg'])
        elif self.instruction:
            picture = await self._next_picture(rev, fields)
            if picture is None or (self.speech and self.speech.parts):
                return wait
            image, thumb = picture
        else:
            return wait

        if self.interrupt_seq > seq:
            self._forget()
            return wait
        t = time.monotonic()
        result = await asyncio.wait_for(self.decide(image, self.instruction, list(self.history)), 7)
        elapsed = round((time.monotonic() - t) * 1000)
        self.metrics['qwen_calls'] += 1
        self.metrics['qwen_ms'] = elapsed
        if self.interrupt_seq > seq or sid != self.sid:
            self.metrics['interrupted'] += 1
            self._forget()
            return wait

        action, more = _wire_action(result)
        if more:
            self.pending = (seq, rev, action)
            self.sent_rev, self.before = rev, thumb
            self.candidate = self.source = None
        else:
            self._forget()
        return dict(action=action, phase='ready', ms=elapsed)
