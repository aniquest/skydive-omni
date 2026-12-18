"""Deploy, test, and benchmark Dive-Omni on the active Colab A100 runtime."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import requests
from colab_cli.common import state
from colab_cli.contents import ContentsClient
from colab_cli.runtime import ColabRuntime

logging.disable(logging.CRITICAL)

HERE = Path(__file__).resolve().parent


def connect_a100():
    live = list(state.client.list_assignments())
    choices = [a for a in live if "A100" in str(a.accelerator.value)]
    if not choices:
        raise SystemExit(f"No active A100 assignment found: {[a.accelerator.value for a in live]}")
    info = choices[0].runtime_proxy_info
    url = info.url.rstrip("/")
    for attempt in range(3):
        try:
            r = requests.get(
                url + "/api/kernels",
                headers={
                    "X-Colab-Client-Agent": "colab-cli",
                    "X-Colab-Runtime-Proxy-Token": info.token,
                },
                params={"authuser": "0", "colab-runtime-proxy-token": info.token},
                timeout=30,
            )
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
    kernels = r.json()
    print("kernels:", [(x.get("id"), x.get("name"), x.get("execution_state")) for x in kernels], flush=True)
    if not kernels:
        raise SystemExit("No active kernels on A100 runtime")
    chosen = next((k for k in kernels if k.get("execution_state") == "idle"), kernels[0])
    return info, ColabRuntime(url, info.token, kernel_id=chosen["id"])


def exec_code(rt: ColabRuntime, code: str, *, timeout: int = 120) -> str:
    results = rt.execute_code(code, timeout=timeout)
    out_parts = []
    for m in results:
        otype = m.get("output_type")
        if otype == "stream":
            txt = m.get("text", "")
            print(txt, end="", flush=True)
            out_parts.append(txt)
        elif otype == "execute_result":
            txt = str(m.get("data", {}).get("text/plain", ""))
            if txt:
                print(txt, flush=True)
                out_parts.append(txt)
        elif otype == "error":
            ename = m.get("ename", "Error")
            evalue = m.get("evalue", "")
            tb = "\n".join(m.get("traceback", []))
            print(f"REMOTE ERROR {ename}: {evalue}\n{tb}", file=sys.stderr, flush=True)
            raise SystemExit(2)
    return "".join(out_parts)


def cmd_precheck(rt: ColabRuntime, _info) -> None:
    exec_code(
        rt,
        """
import os, shutil, subprocess, sys, torch, transformers
print('python:', sys.version.split()[0])
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
print('transformers:', transformers.__version__)
try:
    import minisgl
    print('minisgl:', minisgl.__file__)
except Exception as e:
    print('minisgl IMPORT ERROR:', type(e).__name__, e)
disk = shutil.disk_usage('/content')
print(f'disk free: {disk.free / (1024**3):.1f} GiB / {disk.total / (1024**3):.1f} GiB')
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.used,memory.free,memory.total', '--format=csv,noheader']).decode().strip())
print('resident p:', 'p' in globals() and (p.poll() if p is not None else None))
""",
        timeout=60,
    )


def cmd_deploy_test(rt: ColabRuntime, info) -> None:
    bundle = HERE / "Dive-Omni-Colab.zip"
    assert bundle.is_file(), f"Missing {bundle}"
    print(f"Uploading {bundle} ({bundle.stat().st_size} bytes)...", flush=True)
    ContentsClient(info).upload(str(bundle), "content/Dive-Omni-Colab.zip")
    exec_code(
        rt,
        """
import os, pathlib, shutil, subprocess, sys, zipfile
root = pathlib.Path('/content/dive_omni')
if root.exists():
    shutil.rmtree(root)
root.mkdir(parents=True)
with zipfile.ZipFile('/content/Dive-Omni-Colab.zip') as zf:
    zf.extractall(root)

# Build non-destructive merged minisgl tree under /content/dive_omni/py/minisgl
base_ms = pathlib.Path('/content/asyncbench/async_llm/python/minisgl')
merged_ms = root / 'py' / 'minisgl'
if base_ms.is_dir():
    shutil.copytree(base_ms, merged_ms)
    for src in (root / 'minisgl').rglob('*.py'):
        rel = src.relative_to(root / 'minisgl')
        dst = merged_ms / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print('Merged minisgl into', merged_ms, flush=True)
else:
    raise RuntimeError(f'Base minisgl not found at {base_ms}')

venv_bin = '/content/asyncbench/async_llm/.venv/bin'
venv_py = f'{venv_bin}/python'
py = venv_py if pathlib.Path(venv_py).is_file() else sys.executable
path_val = f"{venv_bin}:{os.environ.get('PATH', '')}" if pathlib.Path(venv_bin).is_dir() else os.environ.get('PATH', '')
env = {**os.environ, 'PATH': path_val, 'PYTHONPATH': f"{root / 'py'}:{root / 'omni'}"}

p_test = subprocess.run(
    [py, '-m', 'unittest', '-v', str(root / 'omni' / 'test_omni_adapter.py')],
    capture_output=True, text=True,
    env=env,
)
print(p_test.stdout)
if p_test.stderr:
    print(p_test.stderr)
assert p_test.returncode == 0, f'unit tests failed: {p_test.returncode}'
""",
        timeout=120,
    )


def cmd_restore_venv(rt: ColabRuntime, _info) -> None:
    exec_code(
        rt,
        """
import pathlib, shutil, subprocess, sys

venv_py = '/content/asyncbench/async_llm/.venv/bin/python'
py = venv_py if pathlib.Path(venv_py).is_file() else sys.executable
uv = shutil.which('uv') or '/usr/local/bin/uv'
for cmd in (
    [uv, 'pip', 'uninstall', '--python', py, 'datasets'],
    [uv, 'pip', 'install', '--python', py, 'huggingface-hub==1.27.0'],
):
    print('Running:', ' '.join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout)
    if p.stderr:
        print(p.stderr)
    assert p.returncode == 0, f'restore venv failed: {p.returncode}'
""",
        timeout=120,
    )


_STOP_PROCS = (
    "/content/asyncbench/worker.py",
    "bench_omni_a100.py",
    "e2e_omni_dive_colab.py",
    "omni_worker.py",
)

def _stop_procs_snippet() -> str:
    patterns = repr(_STOP_PROCS)
    return f"""
if 'p' in globals() and p is not None and hasattr(p, 'poll') and p.poll() is None:
    print('Stopping resident worker p...', flush=True)
    p.terminate()
    p.wait(timeout=15)

ps_out = subprocess.check_output(['ps', '-eo', 'pid,args']).decode()
for line in ps_out.splitlines():
    if any(pat in line for pat in {patterns}):
        pid = int(line.strip().split()[0])
        print(f'Stopping PID {{pid}}...', flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        for _ in range(30):
            try:
                os.kill(pid, 0)
                time.sleep(0.5)
            except ProcessLookupError:
                break

time.sleep(1.0)
print('GPU before launch:', subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.free', '--format=csv,noheader']).decode().strip(), flush=True)
"""


def cmd_benchmark(rt: ColabRuntime, _info, screenspot_n: int, cuda_graph_max_bs: int, timeout: int) -> None:
    exec_code(
        rt,
        f"""
import os, pathlib, signal, subprocess, sys, time
{_stop_procs_snippet()}
root = pathlib.Path('/content/dive_omni')
venv_bin = '/content/asyncbench/async_llm/.venv/bin'
venv_py = f'{{venv_bin}}/python'
py = venv_py if pathlib.Path(venv_py).is_file() else sys.executable
path_val = f"{{venv_bin}}:{{os.environ.get('PATH', '')}}" if pathlib.Path(venv_bin).is_dir() else os.environ.get('PATH', '')
env = {{**os.environ, 'PATH': path_val, 'PYTHONPATH': f"{{root / 'py'}}:{{root / 'omni'}}", 'PYTHONUNBUFFERED': '1'}}

res_path = pathlib.Path('/content/omni_a100_results.json')
res_path.unlink(missing_ok=True)
log_path = pathlib.Path('/content/bench_omni.log')
log_f = open(log_path, 'w')
proc = subprocess.Popen(
    [
        py, '-u', str(root / 'omni' / 'bench_omni_a100.py'),
        '--screenspot-n', '{screenspot_n}',
        '--cuda-graph-max-bs', '{cuda_graph_max_bs}',
        '--out', str(res_path),
    ],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    env=env,
)
print(f'LAUNCHED bench_omni_a100 PID={{proc.pid}}', flush=True)
""",
        timeout=60,
    )


def cmd_start_worker(rt: ColabRuntime, _info, cuda_graph_max_bs: int) -> None:
    exec_code(
        rt,
        f"""
import os, pathlib, signal, subprocess, sys, time
{_stop_procs_snippet()}
root = pathlib.Path('/content/dive_omni')
sock_p = root / 'dive_context.sock'
sock_p.unlink(missing_ok=True)
venv_bin = '/content/asyncbench/async_llm/.venv/bin'
venv_py = f'{{venv_bin}}/python'
py = venv_py if pathlib.Path(venv_py).is_file() else sys.executable
path_val = f"{{venv_bin}}:{{os.environ.get('PATH', '')}}" if pathlib.Path(venv_bin).is_dir() else os.environ.get('PATH', '')
env = {{**os.environ, 'PATH': path_val, 'PYTHONPATH': f"{{root / 'py'}}:{{root / 'omni'}}", 'PYTHONUNBUFFERED': '1'}}

log_path = pathlib.Path('/content/omni_worker_live.log')
log_f = open(log_path, 'w')
proc = subprocess.Popen(
    [
        py, '-u', str(root / 'omni' / 'omni_worker.py'),
        '--socket', str(sock_p),
        '--cuda-graph-max-bs', '{cuda_graph_max_bs}',
    ],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    env=env,
)
print(f'LAUNCHED omni_worker PID={{proc.pid}}', flush=True)
""",
        timeout=60,
    )


def cmd_worker_status(rt: ColabRuntime, _info) -> bool:
    out = exec_code(
        rt,
        """
import pathlib, subprocess
log_p = pathlib.Path('/content/omni_worker_live.log')
sock_p = pathlib.Path('/content/dive_omni/dive_context.sock')
ps_out = subprocess.check_output(['ps', '-eo', 'pid,args']).decode()
running = any('omni_worker.py' in ln for ln in ps_out.splitlines())
log_txt = log_p.read_text(errors='replace') if log_p.is_file() else ''
ready = running and sock_p.exists() and ('DIVE OMNI socket ready' in log_txt)
print('RUNNING:', running)
print('SOCK_EXISTS:', sock_p.exists())
print('READY:', ready)
if log_txt:
    print('---WORKER LOG TAIL---')
    print('\\n'.join(log_txt.splitlines()[-30:]))
""",
        timeout=30,
    )
    return "READY: True" in out


def cmd_start_rtc(rt: ColabRuntime, info) -> None:
    bundle = HERE / "Dive-Omni-Colab.zip"
    assert bundle.is_file(), f"Missing {bundle}"
    print(f"Uploading {bundle} ({bundle.stat().st_size} bytes)...", flush=True)
    ContentsClient(info).upload(str(bundle), "content/Dive-Omni-Colab.zip")
    exec_code(
        rt,
        """
import os, pathlib, signal, socket, subprocess, time, zipfile

ps_out = subprocess.check_output(['ps', '-eo', 'pid,args']).decode()
for line in ps_out.splitlines():
    if 'omni_rtc_receiver.py' in line:
        pid = int(line.strip().split()[0])
        print(f'Stopping prior omni_rtc_receiver PID {pid}...', flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        for _ in range(20):
            try:
                os.kill(pid, 0)
                time.sleep(0.25)
            except ProcessLookupError:
                break

root = pathlib.Path('/content/dive_omni')
with zipfile.ZipFile('/content/Dive-Omni-Colab.zip') as zf:
    for name in zf.namelist():
        if name.startswith(('dive_rtc/', 'omni/')):
            zf.extract(name, root)

sock_ctx = root / 'dive_context.sock'
sock_adm = root / 'rtc_admin.sock'
sock_adm.unlink(missing_ok=True)
assert sock_ctx.exists(), f'Missing {sock_ctx}; start omni_worker first'

log_p = pathlib.Path('/content/omni_rtc_receiver.log')
log_f = open(log_p, 'w')
proc = subprocess.Popen(
    ['/usr/bin/python3', '-u', str(root / 'omni' / 'omni_rtc_receiver.py')],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f'LAUNCHED omni_rtc_receiver PID={proc.pid}', flush=True)
for _ in range(40):
    txt = log_p.read_text(errors='replace') if log_p.is_file() else ''
    if 'OMNI RTC RECEIVER READY' in txt and sock_adm.exists():
        print('OMNI_RTC_READY: True', flush=True)
        break
    if proc.poll() is not None:
        raise RuntimeError(f'omni_rtc_receiver exited {proc.returncode}:\\n{txt}')
    time.sleep(0.25)
else:
    raise TimeoutError(f'Timed out waiting for OMNI RTC RECEIVER READY:\\n{log_p.read_text(errors="replace")}')
""",
        timeout=60,
    )


def cmd_rtc_stats(rt: ColabRuntime, _info) -> str:
    return exec_code(
        rt,
        """
import json, socket
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.settimeout(5)
    s.connect('/content/dive_omni/rtc_admin.sock')
    s.sendall(b'{"op":"stats"}\\n')
    data = b''
    while not data.endswith(b'\\n'):
        chunk = s.recv(65536)
        if not chunk:
            break
        data += chunk
print(json.dumps(json.loads(data.decode()), ensure_ascii=False, indent=2))
""",
        timeout=30,
    )


def cmd_e2e(rt: ColabRuntime, _info, cuda_graph_max_bs: int) -> None:
    exec_code(
        rt,
        f"""
import os, pathlib, signal, subprocess, sys, time
{_stop_procs_snippet()}
root = pathlib.Path('/content/dive_omni')
res_path = pathlib.Path('/content/omni_dive_e2e_results.json')
res_path.unlink(missing_ok=True)
log_path = pathlib.Path('/content/e2e_omni_dive.log')
log_f = open(log_path, 'w')
proc = subprocess.Popen(
    [
        '/usr/bin/python3', '-u', str(root / 'omni' / 'e2e_omni_dive_colab.py'),
        '--cuda-graph-max-bs', '{cuda_graph_max_bs}',
        '--out', str(res_path),
    ],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f'LAUNCHED e2e_omni_dive_colab PID={{proc.pid}}', flush=True)
""",
        timeout=60,
    )


def _poll_job(rt: ColabRuntime, proc_pat: str, log_file: str, res_file: str, extra_log: str = "") -> tuple[bool, bool]:
    out = exec_code(
        rt,
        f"""
import pathlib, subprocess
log_p = pathlib.Path({log_file!r})
res_p = pathlib.Path({res_file!r})
ps_out = subprocess.check_output(['ps', '-eo', 'pid,args']).decode()
running = any({proc_pat!r} in ln for ln in ps_out.splitlines())
print('RUNNING:', running)
print('HAS_RESULT:', res_p.is_file())
if log_p.is_file():
    lines = log_p.read_text(errors='replace').splitlines()
    print('---LOG TAIL---')
    print('\\n'.join(lines[-40:]))
extra_p = pathlib.Path({extra_log!r}) if {extra_log!r} else None
if extra_p and extra_p.is_file() and not res_p.is_file():
    wlines = extra_p.read_text(errors='replace').splitlines()
    print('---WORKER LOG TAIL---')
    print('\\n'.join(wlines[-25:]))
""",
        timeout=30,
    )
    return ("RUNNING: True" in out), ("HAS_RESULT: True" in out)


def _fetch_file(rt: ColabRuntime, remote_path: str, local_name: str) -> None:
    txt = exec_code(
        rt,
        f"""
from pathlib import Path
p_res = Path({remote_path!r})
assert p_res.is_file(), 'Missing {remote_path}'
print(p_res.read_text())
""",
        timeout=30,
    )
    (HERE / local_name).write_text(txt.strip() + "\n")
    print(f"Saved {HERE / local_name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "precheck", "deploy-test", "restore-venv",
            "benchmark", "poll", "fetch",
            "e2e", "poll-e2e", "fetch-e2e",
            "start-worker", "worker-status",
            "start-rtc", "rtc-stats",
        ],
    )
    parser.add_argument("--screenspot-n", type=int, default=50)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    info, rt = connect_a100()
    try:
        if args.action == "precheck":
            cmd_precheck(rt, info)
        elif args.action == "deploy-test":
            cmd_deploy_test(rt, info)
        elif args.action == "restore-venv":
            cmd_restore_venv(rt, info)
        elif args.action == "benchmark":
            cmd_benchmark(rt, info, args.screenspot_n, args.cuda_graph_max_bs, args.timeout)
        elif args.action == "poll":
            _poll_job(rt, "bench_omni_a100.py", "/content/bench_omni.log", "/content/omni_a100_results.json")
        elif args.action == "fetch":
            _fetch_file(rt, "/content/omni_a100_results.json", "omni_a100_results.json")
        elif args.action == "e2e":
            cmd_e2e(rt, info, args.cuda_graph_max_bs)
        elif args.action == "poll-e2e":
            _poll_job(
                rt,
                "e2e_omni_dive_colab.py",
                "/content/e2e_omni_dive.log",
                "/content/omni_dive_e2e_results.json",
                extra_log="/content/omni_worker_e2e.log",
            )
        elif args.action == "fetch-e2e":
            _fetch_file(rt, "/content/omni_dive_e2e_results.json", "omni_dive_e2e_results.json")
        elif args.action == "start-worker":
            cmd_start_worker(rt, info, args.cuda_graph_max_bs)
        elif args.action == "worker-status":
            cmd_worker_status(rt, info)
        elif args.action == "start-rtc":
            cmd_start_rtc(rt, info)
        elif args.action == "rtc-stats":
            cmd_rtc_stats(rt, info)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
