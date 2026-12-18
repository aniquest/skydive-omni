# @title Dive · AsyncLLM + Qwen3-Omni-30B-A3B-Instruct (Thinker-only) A100 验证
import io, os, pathlib, shutil, subprocess, sys, zipfile

root = pathlib.Path('/content/dive_omni')
if root.exists():
    shutil.rmtree(root)
root.mkdir(parents=True)

bundle = pathlib.Path('/content/Dive-Omni-Colab.zip')
assert bundle.is_file(), 'Upload Dive-Omni-Colab.zip to /content first'
with zipfile.ZipFile(io.BytesIO(bundle.read_bytes())) as zf:
    zf.extractall(root)

# Stop any resident Qwen3.5-9B worker so 80GB VRAM is available
if 'p' in globals() and p is not None and p.poll() is None:
    p.terminate()
    p.wait(timeout=15)

# Overlay patched minisgl files onto installed minisgl (preserving compiled kernels)
sys.path.insert(0, str(root / 'omni'))
import bench_omni_a100
print(bench_omni_a100._install_minisgl_overlay(), flush=True)

# Run adapter unit tests (now including PyTorch tensor tests)
subprocess.run(
    [sys.executable, '-m', 'unittest', '-v', str(root / 'omni' / 'test_omni_adapter.py')],
    check=True,
    env={**os.environ, 'PYTHONPATH': str(root / 'omni')},
)

# Run Thinker-only A100 load + AV latency + ScreenSpot-v2 benchmark
subprocess.run(
    [
        sys.executable,
        str(root / 'omni' / 'bench_omni_a100.py'),
        '--screenspot-n', '50',
        '--out', '/content/omni_a100_results.json',
    ],
    check=True,
)
print('Saved /content/omni_a100_results.json')
