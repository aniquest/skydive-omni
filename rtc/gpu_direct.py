"""Explicit entry point for one remote Linux GPU with a public IPv4 interface."""
import argparse
import asyncio
import ipaddress
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import aioice.ice
from backend import Backend
from server import serve

WEIGHTS = Path('/content/minicpm45')
WORKER = Path(__file__).resolve().parents[1] / 'mini' / 'gpu.py'


def check_target(host):
    if sys.platform != 'linux':
        raise RuntimeError('This entry point is only for your remote Linux GPU.')
    addr = ipaddress.IPv4Address(host)
    if not addr.is_global or addr.is_multicast or addr.is_reserved:
        raise ValueError('Supply a public unicast IPv4 address.')
    if str(addr) not in aioice.ice.get_host_addresses(use_ipv4=True, use_ipv6=False):
        raise ValueError('The public address must be assigned directly to this machine.')
    if not ((WEIGHTS / 'config.json').is_file() and (WEIGHTS / 'modeling_minicpmo.py').is_file()
            and any(WEIGHTS.glob('*.safetensors'))):
        raise RuntimeError('Expected a complete existing MiniCPM-o 4.5 snapshot in /content/minicpm45.')


class GpuWorker:
    """One resident worker. Backend.serial owns the request/reply stream."""
    process = None
    broken = False
    streaming = True
    batch_audio = True

    def __init__(self):
        self.write_lock = asyncio.Lock()

    async def read(self):
        while True:
            line = await self.process.stdout.readline()
            if not line:
                raise EOFError('GPU worker exited')
            if line.startswith(b'DIVE_REPLY '):
                row = json.loads(line[len(b'DIVE_REPLY '):])
                if not isinstance(row, dict):
                    raise ValueError('Invalid worker reply')
                return row

    async def start(self):
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
        self.process = await asyncio.create_subprocess_exec(
            sys.executable, '-u', str(WORKER), env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        async with asyncio.timeout(300):
            info = await self.read()
        if not info.get('model') or not info.get('gpu') or 'seq' in info:
            raise RuntimeError('GPU worker did not start')

    async def write_packet(self, packet):
        async with self.write_lock:
            if self.broken or self.process is None or self.process.returncode is not None:
                raise RuntimeError('GPU worker unavailable')
            self.process.stdin.write(json.dumps(packet).encode() + b'\n')
            await self.process.stdin.drain()

    async def stage(self, sid, jpeg):
        await self.write_packet(dict(kind='stage', sid=sid, jpeg=jpeg))

    async def stage_audio(self, sid, seq, pcm):
        await self.write_packet(dict(kind='audio', sid=sid, seq=seq, pcm=pcm))

    async def ask(self, sid, seq, on_event=None, **fields):
        try:
            async with asyncio.timeout(30 if seq == 0 else 10):
                await self.write_packet(dict(sid=sid, seq=seq, **fields))
                while True:
                    row = await self.read()
                    if row.get('sid') != sid or type(row.get('seq')) is not int or row['seq'] != seq:
                        raise ValueError('Mismatched worker reply')
                    if 'event' not in row:
                        break
                    if row['event'] != 'action':
                        raise ValueError('Unknown worker event')
                    if on_event is not None:
                        on_event(row)
        except BaseException:
            self.broken = True
            raise
        if row.get('error'):
            raise RuntimeError('Inference failed')
        return row

    async def close(self):
        p, self.process = self.process, None
        if p is not None and p.returncode is None:
            try:
                p.terminate()
                await asyncio.wait_for(p.wait(), 5)
            except TimeoutError:
                p.kill()
                await p.wait()


async def main(args):
    if not args.remote_linux_gpu:
        raise ValueError('Explicit remote GPU selection required.')
    if not (1024 <= args.port <= 65535 and 1 <= args.minutes <= 120):
        raise ValueError('Use a port from 1024 to 65535 and a duration of 1 to 120 minutes.')
    check_target(args.host)
    # aioice 0.15.1 enumerates every interface by default. In this dedicated
    # process expose only the address used by pinned HTTPS, including for ICE.
    def interfaces(use_ipv4, use_ipv6):
        return [args.host] if use_ipv4 else []

    with patch.object(aioice.ice, 'get_host_addresses', interfaces):
        await serve(args, Backend(GpuWorker(), step=400, stun=None), 'd')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--remote-linux-gpu', action='store_true', required=True,
                        help='Run only on an explicitly selected remote GPU instance.')
    parser.add_argument('--host', required=True, help='public IPv4 assigned to this server')
    parser.add_argument('--phone', type=lambda s: str(ipaddress.IPv4Address(s)),
                        help='optionally limit HTTPS to this phone egress IPv4')
    parser.add_argument('--port', type=int, default=42204)
    parser.add_argument('--minutes', type=int, default=30)
    parser.add_argument('--pair-file', help='exclusive temporary pairing file instead of printing the secret')
    asyncio.run(main(parser.parse_args()))
