"""Encrypted UDP bridge between real Xiaomi 14 Dive App and Colab A100 omni_rtc_receiver."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from pathlib import Path

OMNI_DIR = Path(__file__).resolve().parent
DIVE_RTC = OMNI_DIR.parent / "rtc"
if not DIVE_RTC.is_dir():
    DIVE_RTC = OMNI_DIR.parent / "Dive" / "rtc"
for p in (OMNI_DIR, DIVE_RTC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_on_colab as roc  # noqa: E402
from qwen_udp_link import UdpLink  # noqa: E402
import server  # noqa: E402


class ColabCliCloud:
    """SDP exchange via colab_cli into /content/dive_omni/rtc_admin.sock."""

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    def _exchange_sync(self, offer_sdp: str) -> str:
        last_exc: Exception | None = None
        for _ in range(2):
            _, rt = roc.connect_a100()
            try:
                payload = json.dumps({"op": "answer", "sdp": offer_sdp}, ensure_ascii=False)
                code = f"""
import json, socket
req = {payload!r}
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.settimeout(30)
    s.connect('/content/dive_omni/rtc_admin.sock')
    s.sendall(req.encode('utf-8') + b'\\n')
    data = b''
    while not data.endswith(b'\\n'):
        chunk = s.recv(65536)
        if not chunk:
            break
        data += chunk
print('RTC_ADMIN_RESP:' + data.decode('utf-8').strip(), flush=True)
"""
                out = roc.exec_code(rt, code, timeout=45)
                for line in out.splitlines():
                    if line.startswith("RTC_ADMIN_RESP:"):
                        resp = json.loads(line.split("RTC_ADMIN_RESP:", 1)[1])
                        if "error" in resp:
                            raise RuntimeError(resp["error"])
                        return str(resp["sdp"])
                raise RuntimeError(f"Missing RTC_ADMIN_RESP in Colab output: {out[:400]}")
            except RuntimeError as exc:
                last_exc = exc
                if "Connection was lost" not in str(exc):
                    raise
            finally:
                rt.stop()
        assert last_exc is not None
        raise last_exc

    async def answer(self, offer_sdp: str) -> str:
        return await asyncio.to_thread(self._exchange_sync, offer_sdp)


async def watch(link: UdpLink) -> None:
    previous = None
    while True:
        current = link.stats()
        if current != previous:
            print("UDP_FORWARD", json.dumps(current, sort_keys=True), flush=True)
            previous = current
        await asyncio.sleep(1.5)


async def main(args: argparse.Namespace) -> None:
    if not 1 <= args.minutes <= 120 or not 1024 <= args.port <= 65535:
        raise ValueError("Invalid duration or port")
    cloud = ColabCliCloud()
    if args.mode == "c":
        await server.serve(args, cloud, "c")
        return
    if not args.phone:
        raise ValueError("--phone is required when --mode f is used")
    link = UdpLink(cloud, args.host, args.phone)
    monitor = asyncio.create_task(watch(link))
    try:
        await server.serve(args, link, "f")
    finally:
        monitor.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mode", choices=["c", "f"], default="c")
    p.add_argument("--host", required=True)
    p.add_argument("--phone", default="")
    p.add_argument("--pair-file", type=Path, required=True)
    p.add_argument("--port", default=42208, type=int)
    p.add_argument("--minutes", default=30, type=int)
    asyncio.run(main(p.parse_args()))
