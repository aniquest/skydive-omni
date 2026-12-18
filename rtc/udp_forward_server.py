"""Opt-in LAN forwarding for one paired phone and its Colab WebRTC endpoint.

The browser only exchanges SDP. The handset must approve an f-mode pairing.
No support for forwarding TCP, arbitrary datagrams, multiple destinations,
local media decoding, or automatic fallback from direct mode.
"""
import argparse
import asyncio
import contextlib
import json
from pathlib import Path
from colab_signaling import Cloud
from qwen_udp_link import UdpLink
import server

async def watch(link):
    previous=None
    while True:
        current=link.stats()
        if current!=previous:
            print("UDP_FORWARD",json.dumps(current,sort_keys=True),flush=True)
            previous=current
        await asyncio.sleep(2)

async def main(args):
    if not 1<=args.minutes<=120 or not 1024<=args.port<=65535:
        raise ValueError('Invalid duration or port')
    link=UdpLink(Cloud(udp_forward=True),args.host,args.phone)
    monitor=asyncio.create_task(watch(link))
    try:
        await server.serve(args,link,'f')
    finally:
        monitor.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--host',required=True)
    p.add_argument('--phone',required=True)
    p.add_argument('--pair-file',type=Path,required=True)
    p.add_argument('--port',default=42208,type=int)
    p.add_argument('--minutes',default=30,type=int)
    asyncio.run(main(p.parse_args()))
