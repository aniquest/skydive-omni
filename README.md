# Skydive-Omni

Real-time WebRTC screen + voice Android automation agent powered by **AsyncLLM (`minisgl`) + Qwen3-Omni-30B-A3B-Instruct (Thinker-only)** and the **Dive** Android accessibility client.

---

## Architecture

```text
+-----------------------------------+        WebRTC (Opus 48kHz + VP8 + DataChannel)        +------------------------------------------+
| Android App (`android/`)          | <-----------------------------------------------------> | Python RTC Backend (`rtc/`)              |
| - MediaProjection screen stream   |   100ms PCM / frame diff / actions / live captions      | - `backend.py` (100ms PCM drain)         |
| - Full-screen mic audio (`mic`)   |                                                         | - `qwen_continuous.py` (`OmniContinuous`)|
| - Accessibility executor & overlay|                                                         +--------------------+---------------------+
| - Floating live caption bar       |                                                                              | Unix socket (AV + ctrl)
+-----------------------------------+                                                                              v
                                                                                              +------------------------------------------+
                                                                                              | Colab A100 Worker (`omni/`)              |
                                                                                              | - `omni_worker.py` (`AsyncLLM` Thinker)  |
                                                                                              | - `omni_context_job.py` (ms VAD + KV)    |
                                                                                              | - `omni_adapter.py` (Mel + TMRoPE)       |
                                                                                              | - `minisgl_patches/` (Qwen3-Omni MoE)    |
                                                                                              +------------------------------------------+
```

### Key Features Implemented
- **Thinker-Only `Qwen3-Omni` on `AsyncLLM`**: Strips `talker.*` and `code2wav.*` weights (`omni_adapter.py`), loading the 13 Thinker safetensors shards (`visual` + `audio_tower` + 48-layer GQA + 128-expert Top-8 MoE) with PagedAttention KV cache and CUDA Graph decode (`cuda_graph_max_bs=4`).
- **Chronological Sliding-Window `CacheBlock` KV (`BoundedStreamContext`)**: Keeps audio utterances and vision frames in true arrival order, evicts oldest blocks per modality cleanly, and discards aborted/turn blocks so `WAIT` turns never pollute context.
- **100ms Audio Chunking + Adaptive ms VAD**: Resamples WebRTC Opus into 100ms 16 kHz mono PCM chunks (`backend.py`) with adaptive noise-floor RMS VAD (`200ms` pre-roll, `200ms` trailing silence hangover, `4s` cap) and immediate `speech_interrupt` / `rev` `ABORT` during decode.
- **Action-First Early Emit + Live Floating Captions**: Generates `{"act":[...],"said":"..."}` and dispatches `candidate` actions immediately upon closing `]` before streaming the spoken transcription (`said`) to `LiveBar` on Android (`DiveService` / `LiveBar` / `RtcShare` / `RtcSession`).
- **Android Accessibility & Fuzzy Matching**: Matches UI widgets and installed launchers with whitespace/case normalization (`Scene.compact`, `OmniExternal.launch`) and keeps voice sessions alive with bounded retry on unapplied taps.

---

## Verified Benchmarks (Colab A100-SXM4-80GB)

Measured via `omni/bench_omni_a100.py` (`omni/results/omni_a100_results.json`) with `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`cuda_graph_max_bs=4`, `bfloat16`):

| Metric | Measured Result |
| :--- | :--- |
| Model load time (Thinker-only) | `36.45 s` |
| Peak VRAM allocated | `68.1 GiB` |
| KV Cache pool capacity | `8.65 GiB` (`94,517` tokens) |
| Audio prefill p50 (200ms / 400ms) | `121.03 ms` / `119.52 ms` |
| Vision prefill p50 | `133.98 ms` |
| Action decode p50 / p95 | `220.06 ms` / `224.10 ms` (first token `~106–112 ms`) |
| ScreenSpot-v2 Android (50 samples) | `47 / 50` (`94.0%`, `p50 = 246.8 ms`) |

---

## Repository Layout

- `android/` — Dive Android client Java sources, manifest, overlay UI, accessibility executor, and standalone build script (`assemble.sh`).
- `rtc/` — `aiortc` WebRTC server, continuous control flows (`qwen_continuous.py`, `OmniContinuousFlow`), signaling helpers, and 141 unit/E2E loopback tests.
- `omni/` — `AsyncLLM` Qwen3-Omni Thinker integration:
  - `omni_adapter.py`: Config extraction, safetensors key remapping, Whisper-compatible 128-bin log-mel spectrogram, audio length math, TMRoPE position helpers.
  - `omni_context_job.py`: Streaming AV Unix socket worker, ms-based adaptive VAD, `BoundedStreamContext`, action-first early emit.
  - `omni_worker.py` / `omni_rtc_receiver.py` / `dive_omni_bridge.py` / `run_on_colab.py`: Colab A100 deployment & Android WebRTC bridge.
  - `minisgl_patches/` & `async_llm_qwen3_omni.patch`: Patches against upstream `AsyncLLM` (`minisgl`) adding Qwen3-Omni MoE audio/vision/DeepStack + TMRoPE support.
  - `hf_config/` & `results/`: Pinned Qwen3-Omni Thinker configs and A100 benchmark JSONs.

---

## Quick Start

### 1. Run Local Verification
```bash
# Omni adapter unit tests (Tensor tests run on GPU runtime)
python3 -m unittest -v omni/test_omni_adapter.py

# Full RTC + WebRTC E2E loopback suite (requires aiortc, av, numpy, pillow)
./check.sh
```

### 2. Build Android APK (`android/`)
Download `io.github.webrtc-sdk:android:150.7871.10` AAR into `android/app/libs/android-150.7871.10.aar` (matching SHA-256 in `android/assemble.sh`), then run:
```bash
./android/assemble.sh
adb install -r android/build/Dive.apk
```

### 3. Deploy Worker & Connect Android
1. Apply `omni/async_llm_qwen3_omni.patch` (or overlay `omni/minisgl_patches/python/minisgl`) onto an `AsyncLLM` environment on an A100 80GB GPU.
2. Bundle `omni/` + `rtc/` into `omni/Dive-Omni-Colab.zip` and run:
   ```bash
   python3 omni/run_on_colab.py deploy-test
   python3 omni/run_on_colab.py start-worker --cuda-graph-max-bs 4
   python3 omni/run_on_colab.py start-rtc
   ```
3. Map ADB port `42208` and start the local signaling bridge:
   ```bash
   adb reverse tcp:42208 tcp:42208
   python3 omni/dive_omni_bridge.py --mode c --host 127.0.0.1 --port 42208 --minutes 30 --pair-file /tmp/dive_omni_pair.pin
   ```
4. Pair the generated temporary token in the **Dive** Android app and start full-screen voice control.
