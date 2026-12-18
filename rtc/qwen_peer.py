"""Colab adapter for Dive's existing WebRTC receiver and a resident Qwen worker.

With backend.py on sys.path (or executed in this notebook), run:

    from qwen_peer import QwenHost
    _rtc_host = QwenHost(infer, transcribe=transcribe)
    b = _rtc_host.backend
    rtc_stats, rtc_close = _rtc_host.stats, _rtc_host.close

Then run the original forward_colab.py cell for encrypted relay pairing.
Callbacks run on the RTC event loop. Offload blocking GPU / IPC work in them.
infer(PIL_RGB, instruction) -> awaitable [x,y] in 0..1000, or None.
transcribe(pcm_s16le_mono_16khz_bytes) -> awaitable str, optional.
rtc_close() leaves the notebook's model worker alive.
"""
import asyncio
import base64
import collections
import io
import math
import re
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout

from PIL import Image

if 'Backend' not in globals():
    from backend import Backend


TARGET_TEXT = 'Click the center of the blue square.'


class _Speech:
    """Segment PCM in 20 ms windows. Retain 180 ms of context before onset."""
    def __init__(self):
        self.lead = collections.deque(maxlen=9)
        self.parts = []
        self.voiced = self.quiet = 0

    def push(self, pcm):
        # Dive delivers complete 400 ms units, sometimes several at once.
        for i in range(0, len(pcm), 640):
            block = pcm[i:i+640]
            samples = memoryview(block).cast('h')  # little endian on Colab
            loud = sum(x*x for x in samples) >= len(samples) * 200**2
            if not self.parts:
                if not loud:
                    self.lead.append(block)
                    continue
                self.parts.extend(self.lead)
                self.lead.clear()
            self.parts.append(block)
            self.voiced += int(loud)
            self.quiet = 0 if loud else self.quiet + 1
            if self.quiet >= 14 or len(self.parts) >= 400:
                if self.voiced >= 6:
                    yield b''.join(self.parts)
                self.parts.clear()
                self.voiced = self.quiet = 0


def _board_task(text):
    red = re.search(r'[红紅]|\bred\b', text, re.I)
    blue = re.search(r'[蓝藍兰]|\bblue\b', text, re.I)
    if bool(red) == bool(blue):
        return ''
    return 'Click the red button.' if red else 'Click the blue button.'


def _qwen_rgb(jpeg):
    with Image.open(io.BytesIO(base64.b64decode(jpeg, validate=True))) as im:
        return im.convert('RGB')


def _qwen_action(mode, point):
    if (not isinstance(point, (tuple, list)) or len(point) != 2 or
            not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1000
                    for v in point)):
        return 'WAIT'
    x, y = map(round, point)
    if mode == 'board':
        return 'LEFT' if x < 500 else 'RIGHT'
    return f'TAP:坐标@{x},{y}'


class QwenEngine:
    """Backend.serial owns this adapter. Frames and audio never leave Colab."""
    batch_audio = True

    def __init__(self, infer, transcribe=None, task=''):
        self.infer, self.transcribe = infer, transcribe
        self.task = task.strip()
        self.speech = self.mode = None
        self.metrics = {}

    async def start(self):
        if not callable(self.infer) or (self.transcribe is not None and not callable(self.transcribe)):
            raise TypeError('Expected async infer and optional async transcribe')

    async def close(self):
        self.task = ''
        self.speech = self.mode = None

    async def ask(self, sid, seq, **fields):
        if seq == 0:
            self.mode = fields['mode']
            self.speech = _Speech() if self.transcribe and self.mode != 'target' else None
            self.metrics = dict(qwen_calls=0, qwen_ms=0, asr_calls=0, asr_ms=0)
            return dict(ready=True, step=fields['step'])
        if seq < 0:
            if self.mode == 'screen':
                self.task = ''
            self.speech = self.mode = None
            return {}

        # Backend.next_input selects a fresh tagged picture immediately in
        # target mode. Its 16-bit revision header has already been removed.
        if self.mode == 'target':
            instruction = TARGET_TEXT
        elif self.mode == 'screen' and self.task:
            instruction, self.task = self.task, ''
        else:
            instruction = ''
            if self.speech:
                for utterance in self.speech.push(base64.b64decode(fields['pcm'], validate=True)):
                    t = time.monotonic()
                    text = (await asyncio.wait_for(self.transcribe(utterance), 7) or '').strip()
                    self.metrics['asr_calls'] += 1
                    self.metrics['asr_ms'] = round(1000 * (time.monotonic() - t))
                    instruction = _board_task(text) if self.mode == 'board' else text

        if not instruction:
            return dict(action='WAIT', phase='listening')
        image = await asyncio.to_thread(_qwen_rgb, fields['jpeg'])
        t = time.monotonic()
        point = await asyncio.wait_for(self.infer(image, instruction), 7)
        elapsed = round(1000 * (time.monotonic() - t))
        self.metrics['qwen_calls'] += 1
        self.metrics['qwen_ms'] = elapsed
        return dict(action=_qwen_action(self.mode, point), ms=elapsed, phase='ready')


class QwenHost:
    """Host API used by forward_colab._ForwardExperiment, with no model ownership."""
    def __init__(self, infer, transcribe=None, task=''):
        self.loop = asyncio.new_event_loop()
        self.backend = Backend(QwenEngine(infer, transcribe, task), step=400,
                               stun='stun:stun.l.google.com:19302')
        self.thread = threading.Thread(target=self._run, name='Dive-Qwen-RTC', daemon=True)
        self.thread.start()
        try:
            self.call(self.backend.start(), 10)
        except BaseException:
            self.close()
            raise

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        self.loop.close()

    def call(self, coroutine, seconds):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        try:
            return future.result(timeout=seconds)
        except FutureTimeout:
            future.cancel()
            raise

    def set_task(self, instruction):
        """Supply one instruction for the current or next screen-sharing session."""
        self.loop.call_soon_threadsafe(setattr, self.backend.model, 'task', instruction.strip())

    def stats(self):
        async def snapshot():
            stats = self.backend.stats()
            if stats.get('text_mode'):
                return stats
            return {**stats, **self.backend.model.metrics}
        return self.call(snapshot(), 3) if self.thread.is_alive() else {}

    def close(self):
        if self.thread.is_alive():
            try:
                self.call(self.backend.close(), 10)
            finally:
                self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join(timeout=3)
