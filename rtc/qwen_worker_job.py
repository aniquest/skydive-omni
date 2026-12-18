"""Run inside the already-loaded AsyncLLM worker with the mobile benchmark functions."""
import asyncio
import hashlib
import json
import os
import struct
import time
from PIL import Image


async def dive_start(path, mobile, fast=None, decide=None):
    lock = asyncio.Lock()
    # A fresh cache per bound socket. Staging never queues behind decoding.
    factory = getattr(decide, 'stream_factory', None)
    stream = factory() if factory else None
    staging = asyncio.Lock()

    async def request(reader, writer):
        data = None
        try:
            n, size = struct.unpack('!II', await asyncio.wait_for(reader.readexactly(8), 5))
            if not (0 < n <= 65536 and 0 < size <= 8_000_000):
                return
            meta = json.loads(await asyncio.wait_for(reader.readexactly(n), 5))
            w, h = meta['size']
            if not (0 < w <= 2048 and 0 < h <= 2048 and size == w*h*3):
                return
            raw = await asyncio.wait_for(reader.readexactly(size), 5)
            kind = meta.get('kind')
            im = Image.frombytes('RGB', (w, h), raw)
            # Match actual content, including shape, even when clients mutate
            # an image or use the same revision number in two sessions.
            if stream and kind in ('stage', 'action'):
                key = (w, h, hashlib.blake2b(raw, digest_size=16).digest())
            async with staging if kind == 'stage' else lock:
                if reader.at_eof():
                    return
                t = time.perf_counter()
                if kind == 'stage':
                    data = await stream.stage(key, im) if stream else dict(staged=False)
                elif kind == 'action' and stream:
                    data = await stream.decide(key, im, meta['text'], meta['history'], reader.at_eof)
                elif kind == 'action':
                    if decide is None:
                        raise RuntimeError('No screen policy configured')
                    action, more = await decide(im, meta['text'], meta['history'])
                    data = dict(action=action, more=more)
                else:
                    if fast is not None and meta.get('fast') and meta['text'] == 'Click the center of the blue square.':
                        xy, _ = await fast(im.resize((224, 224), Image.Resampling.BILINEAR), 'blue')
                    else:
                        xy, _ = await mobile(im, meta['text'])
                    xy = [int(x) for x in xy] if xy is not None else None
                    data = dict(xy=xy)
                data['ms'] = round((time.perf_counter()-t)*1000, 1)
        except Exception as exc:
            data = dict(error=type(exc).__name__)
        finally:
            try:
                if data is not None and not reader.at_eof():
                    writer.write(json.dumps(data).encode()+b'\n')
                    await writer.drain()
            except ConnectionError:
                # Cancellation closes the IPC socket between token steps.
                pass
            finally:
                writer.close()

    path.unlink(missing_ok=True)
    server = await asyncio.start_unix_server(request, path=str(path))
    os.chmod(path, 0o600)
    return server


async def dive_bind(path, mobile, fast=None, decide=None):
    global dive_server
    if 'dive_server' in globals():
        dive_server.close()
        await dive_server.wait_closed()
    dive_server = await dive_start(path, mobile, fast, decide)
    print('DIVE QWEN socket ready', flush=True)
