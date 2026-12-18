"""Live A100 configuration. Only the cloud VM imports faster_whisper.

Companion for qwen_worker_job.py. Use load_live_host after the AsyncLLM
worker has bound qwen.sock. No network port or credential is opened here.
"""
import asyncio
import base64
import time

from qwen_peer import QwenHost, QwenEngine, _Speech, _board_task, _qwen_action, _qwen_rgb
from qwen_client import QwenClient


class PartialBoard:
    """Allow one early action for a known red/blue target per speech segment."""
    def __init__(self, transcribe):
        self.transcribe = transcribe
        self.speech = _Speech()
        self.sent = False

    async def run(self, pcm, metrics):
        task = ''
        for finished in self.speech.push(pcm):
            if not self.sent:
                task = await self.read(finished, metrics)
            self.sent = False
        if not task and not self.sent and self.speech.voiced >= 12 and len(self.speech.parts) >= 18:
            task = await self.read(b''.join(self.speech.parts), metrics)
            self.sent = bool(task)
        return task

    async def read(self, pcm, metrics):
        t = time.monotonic()
        text = await asyncio.wait_for(self.transcribe(pcm), 5)
        metrics['asr_calls'] += 1
        metrics['asr_ms'] = round((time.monotonic()-t)*1000)
        return _board_task(text)


class LiveEngine(QwenEngine):
    async def ask(self, sid, seq, **fields):
        if seq <= 0:
            self.partial = PartialBoard(self.transcribe) if fields.get('mode') == 'board' else None
            return await super().ask(sid, seq, **fields)
        if self.mode != 'board':
            return await super().ask(sid, seq, **fields)
        prompt = await self.partial.run(base64.b64decode(fields['pcm'], validate=True), self.metrics)
        if not prompt:
            return dict(action='WAIT', phase='listening')
        image = await asyncio.to_thread(_qwen_rgb, fields['jpeg'])
        t = time.monotonic()
        point = await asyncio.wait_for(self.infer(image, prompt), 7)
        self.metrics['qwen_calls'] += 1
        self.metrics['qwen_ms'] = round((time.monotonic()-t)*1000)
        return dict(action=_qwen_action('board', point), ms=self.metrics['qwen_ms'], phase='ready')


def load_live_host(socket_path):
    """Run in the Colab IPython process. Return the host and its timing client."""
    import ctypes
    import glob
    import numpy as np
    from faster_whisper import WhisperModel
    from opencc import OpenCC
    from qwen_actions import ActionEngine
    from qwen_continuous import ContinuousFlow, ContextClient
    from pathlib import Path
    stream = ContextClient(Path(socket_path).with_name('dive_context.sock'))

    for suffix in ['cublas/lib/libcublas.so.12', 'cudnn/lib/libcudnn.so.9']:
        for path in glob.glob('/usr/local/lib/python*/dist-packages/nvidia/'+suffix):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    board_asr = WhisperModel('small', device='cuda', compute_type='float16')
    screen_asr = WhisperModel('turbo', device='cuda', compute_type='float16')
    converter = OpenCC('t2s')
    client = QwenClient(socket_path, fast=True)

    def decode(pcm, language):
        model = board_asr if language is None else screen_asr
        samples = np.frombuffer(pcm, '<i2').astype('float32')/32768
        segments, _ = model.transcribe(samples, language=language, beam_size=1,
                                       condition_on_previous_text=False,
                                       without_timestamps=True, temperature=0)
        text = ''.join(x.text for x in segments).strip()
        return text if language is None else converter.convert(text)

    async def transcribe(pcm):
        return await asyncio.to_thread(decode, pcm, None if live.mode == 'board' else 'zh')

    decode(bytes(32000), 'zh')
    live = ActionEngine(client.infer, transcribe, client.decide)
    host = QwenHost(client.infer, transcribe)

    async def adopt():
        await live.start()
        host.backend.model = live
        host.backend.text_factory = lambda peer: ContinuousFlow(peer, stream)

    try:
        host.call(adopt(), 5)
    except BaseException:
        host.close()
        raise
    return host, client
