"""Local IPC in the Colab VM only. Never writes audio or screen contents to storage."""
import asyncio
import collections
import json
import struct


class QwenClient:
    request_timeout = 4.0

    def __init__(self, path, asr=None, fast=False):
        self.path = str(path)
        self.asr = asr
        self.fast = fast
        self.times = collections.deque(maxlen=1200)
        self.metrics = collections.Counter()

    async def infer(self, im, text):
        result = await self._request(im, dict(size=im.size, text=text, fast=self.fast))
        return result['xy']

    async def stage(self, im):
        """Prepare an immutable visual prefix while ASR or another decode runs."""
        result = await self._request(im, dict(size=im.size, kind='stage'))
        self.metrics['stage_calls'] += 1
        self.metrics['stage_prefills'] += int(result.get('prefilled', False))
        self.metrics['stage_ms'] = result['ms']
        return result.get('staged') is True

    async def decide(self, im, instruction, previous_actions):
        result = await self._request(im, dict(size=im.size, text=instruction, kind='action',
                                            history=list(previous_actions)))
        if 'cache_hit' in result:
            self.metrics['cache_hits' if result['cache_hit'] else 'cache_misses'] += 1
            self.metrics['decode_tokens'] = result['tokens']
        self.metrics['decision_ms'] = result['ms']
        return result['action'], result['more']

    async def _request(self, im, payload):
        meta = json.dumps(payload, ensure_ascii=False).encode()
        raw = (im if im.mode == 'RGB' else im.convert('RGB')).tobytes()
        writer = None
        try:
            # A portrait image can exceed the entire socket buffer. Apply the
            # deadline to connect + write + reply, including a stuck drain().
            async with asyncio.timeout(self.request_timeout):
                reader, writer = await asyncio.open_unix_connection(self.path)
                writer.write(struct.pack('!II', len(meta), len(raw))+meta)
                writer.write(raw)
                await writer.drain()
                result = json.loads(await reader.readline())
        finally:
            # Each socket carries exactly one request. Flush-on-close would
            # keep the session lock forever if the worker stopped reading.
            if writer is not None:
                writer.transport.abort()
        if 'error' in result:
            raise RuntimeError(result['error'])
        if payload.get('kind') != 'stage':
            self.times.append(result['ms'])
        return result

    async def transcribe(self, pcm):
        import numpy as np
        audio = np.frombuffer(pcm, '<i2').astype('float32') / 32768

        def decode():
            segments, _ = self.asr.transcribe(audio, language='zh', beam_size=1,
                                              condition_on_previous_text=False,
                                              without_timestamps=True, temperature=0)
            return ''.join(seg.text for seg in segments).strip()

        return await asyncio.to_thread(decode)
