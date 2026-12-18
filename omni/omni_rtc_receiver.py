"""Colab WebRTC receiver hosting Dive Backend + OmniContinuousFlow over Unix admin IPC."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
from pathlib import Path

ROOT = Path("/content/dive_omni")
for extra in (ROOT / "dive_rtc", ROOT / "omni"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from backend import Backend  # noqa: E402
from qwen_continuous import ContextClient, OmniContinuousFlow  # noqa: E402
from qwen_public_ice import public_sdp  # noqa: E402


async def serve(
    context_sock: Path,
    admin_sock: Path,
    stun: str,
    step_ms: int,
) -> None:
    client = ContextClient(str(context_sock))
    backend = Backend(
        None,
        step=step_ms,
        stun=stun,
        text_factory=lambda peer: OmniContinuousFlow(peer, client),
    )
    await backend.start()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        resp: dict
        try:
            line = await asyncio.wait_for(reader.readline(), 5)
            req = json.loads(line.decode("utf-8"))
            op = req.get("op")
            if op == "answer":
                sdp = req.get("sdp", "")
                if (
                    backend.serial.locked()
                    or backend.signaling.locked()
                    or not backend.stun
                    or not isinstance(sdp, str)
                    or len(sdp) > 65536
                    or not sdp.startswith("v=0")
                    or " typ relay" in sdp
                ):
                    raise ValueError("Invalid SDP offer or receiver busy")
                offer = public_sdp(sdp)
                reply = await asyncio.wait_for(backend.answer(offer, use_stun=True), 28)
                resp = {"sdp": public_sdp(reply)}
            elif op == "stats":
                resp = {"stats": dict(backend.stats())}
            else:
                raise ValueError(f"Unsupported op: {op}")
        except Exception as exc:
            resp = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            writer.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            await writer.drain()
        finally:
            writer.close()

    admin_sock.parent.mkdir(parents=True, exist_ok=True)
    admin_sock.unlink(missing_ok=True)
    server = await asyncio.start_unix_server(handle, path=str(admin_sock), limit=262144)
    os.chmod(admin_sock, 0o600)
    print(f"OMNI RTC RECEIVER READY {admin_sock}", flush=True)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass

    try:
        async with server:
            await stop.wait()
    finally:
        server.close()
        await server.wait_closed()
        await backend.close()
        admin_sock.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-sock", default=str(ROOT / "dive_context.sock"))
    parser.add_argument("--admin-sock", default=str(ROOT / "rtc_admin.sock"))
    parser.add_argument("--stun", default="stun:stun.l.google.com:19302")
    parser.add_argument("--step", type=int, default=400)
    args = parser.parse_args()
    asyncio.run(serve(Path(args.context_sock), Path(args.admin_sock), args.stun, args.step))


if __name__ == "__main__":
    main()
