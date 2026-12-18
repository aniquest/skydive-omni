"""Assemble the self-contained Colab notebook without running the GPU or signaling code."""
import ast
import json
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MINI = ROOT.parent / 'mini'


def read(path):
    return path.read_text(encoding='utf-8')


def gpu_cells():
    worker=read(MINI/'gpu.py')
    compile(worker, 'dive_engine.py', 'exec')
    return read(ROOT/'colab_setup.py'), read(ROOT/'colab_worker.py').replace('__WORKER__',worker)


INTRO = """# Dive · Android 与 Colab 实时视听

MiniCPM-o 4.5 在你的 Colab GPU 上运行。Android 通过 WebRTC 发送 VP8 视频和 Opus 音频，接收模型返回的动作，并在手机上复核后执行。

**请逐格运行，勿使用「全部运行」。** 选择 L4 或更大显存的 GPU，依次运行第 1、2、3 格。第 4 格是默认关闭的可选加密转发，第 5 格只在结束时运行。首次下载约 18.7 GB 权重，使用 GPU 会消耗计算单元。无需挂载云盘或提供模型密钥。

- **Colab · 直连** 由 Mac 协助交换连接信息，音画直接在手机与 Colab 间传输。
- **Colab · 加密转发** 需要你单独同意。Mac 和浏览器转发加密数据包，Colab 负责解码与推理。两种路径均支持视听测试和手动授权的屏幕共享。两种方式都不在 Mac 上运行模型。

建议先用合成语音样例测试，或从首页打开「随机方块」做 60 秒视觉测试。仅方块模式使用 6 × 6 网格标记，普通屏幕使用原图。主动开启麦克风后，原声随画面发送到你的 Colab 实例。手机保存限时配对后打开 Dive 即尝试建立数据通道，待机不收音或录屏。点「共享屏幕并说话」并在系统中授权后，整个屏幕与麦克风原声都会发送至你的 Colab，切换应用仍然继续。先隐藏通知和隐私内容。点浮条或通知停止，最长 90 秒。不要分享临时配对信息或带有运行输出的笔记本。"""

SETUP = """# WebRTC runs in the notebook kernel. The model has its own Python environment.
import sys, subprocess
if sys.version_info < (3, 11):
    raise RuntimeError('请选 Python 3.11 或更新的 Colab 运行时')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check',
                'aiortc==1.17.2', 'av==19.1.0', 'pillow>=9.1', 'huggingface_hub>=0.31'], check=True)
"""

PAIR = """## 3　启动 WebRTC 接收端

**两种路径均需先运行本格。** 运行后会出现「配对 Dive WebRTC」按钮。若你已经决定使用加密转发，跳过本格的配对按钮，直接按第 4 格操作。

### 使用直连

1. 在 Mac 上进入项目的 `rtc` 目录。首次使用时，在独立 Python 环境执行 `python -m pip install -r requirements-signaling.txt`。手机与 Mac 需在同一可互访的局域网。
2. 将下面命令中的两个地址替换为实际的局域网 IPv4，然后在 Mac 终端运行。

   ```bash
   python server.py --cloud --host <Mac局域网IPv4> --phone <手机局域网IPv4>
   ```

3. 在这台 Mac 上的 Colab 页面点 **配对 Dive WebRTC**，在弹出的本机页面输入终端显示的 16 位临时码。手机首页点 **配对**，粘贴终端中第 5 段为 `c` 的完整长配对串（包括末尾过期时间）。确认手机显示「Colab · 直连」后点 **视听测试 → 样例测试**。
4. 保持笔记本和本机配对页打开。可在新单元运行 `rtc_stats()`。`video` 是解码画面数，`audio` 是收到的音频毫秒数，`video_empty` 是跳过的空视频帧。音频每 400 毫秒成段，积压时可合并最多三段，按末段时间匹配画面。随机方块按新版画面触发推理，不等静音。

直连可用时请跳过第 4 格。连接失败不会自动切换到转发。"""

FORWARD = """## 4　可选 · 通过 Mac 加密转发

若直连受限，并且你同意 Mac 与浏览器转发加密数据包，可使用此实验模式。网络延时可能增加。请保持配对页与 Colab 标签页打开并可见。

1. 确保本次会话已运行第 3 格。若正在直连测试，先在手机上停止，关闭直连弹窗，并在 Mac 终端按 Ctrl+C 结束旧进程。
2. 使用第 3 格介绍的 Mac 环境，在 `rtc` 目录运行以下命令。两个地址都必须替换为本次实际地址。

   ```bash
   python server.py --cloud --forward --host <Mac局域网IPv4> --phone <手机局域网IPv4>
   ```

3. 勾选下方的 `allow_encrypted_forward` 后运行本格。若没有复选框，可将首行的 `False` 改为 `True`。点 **配对 Dive 加密转发**，在本机弹窗输入这次新生成的 16 位临时码。
4. 在手机上使用本次第 5 段为 `f` 的完整长配对串（保留末尾过期时间），确认显示「Colab · 加密转发」并点 **同意加密转发**。再点 **视听测试 → 样例测试**。可在新单元运行 `forward_stats()` 检查转发包数与实际收帧。
5. 若要恢复直连，先停止手机测试、关闭弹窗并结束 Mac 转发进程。重新运行第 3 格并使用新生成的直连配对信息。"""

RESET = """# 重建接收端或结束会话前，在所属事件循环中关闭可选的转发套接字。
def _close_forward():
    current = globals().pop('_rtc_forward', None)
    if current is not None and current.host.thread.is_alive():
        async def close_socket():
            current.close()
        current.host.call(close_socket(), 3)

_close_forward()
"""

OPT_IN = """allow_encrypted_forward = False  #@param {type:"boolean"}
if not allow_encrypted_forward:
    if globals().get('_rtc_forward') is not None:
        try:
            _close_forward()
        finally:
            rtc_close()
        print('已关闭加密转发与接收端。重新连接前请先运行第 3 格。')
    else:
        print('未开启加密转发。若需使用，请先阅读并同意上方说明。')
elif ('_rtc_host' not in globals() or not _rtc_host.thread.is_alive()
      or not _rtc_host.backend.started or 'worker' not in globals() or worker.poll() is not None):
    raise RuntimeError('请先在同一运行时启动模型并运行第 3 格 WebRTC 接收端。')
else:
"""

STOP = """# 仅在结束时运行。即使一项清理失败，也尝试释放后续资源。
import subprocess
try:
    if callable(globals().get('_close_forward')):
        _close_forward()
finally:
    try:
        if callable(globals().get('rtc_close')):
            rtc_close()
    finally:
        if 'worker' in globals() and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=5)
        print('已停止模型进程。请断开并删除 Colab 运行时以释放 GPU。')
"""


def cell(name, body, code=False):
    c = dict(id=name, cell_type='code' if code else 'markdown', metadata={},
             source=(body.strip() + '\n').splitlines(True))
    if code:
        c.update(execution_count=None, outputs=[])
    return c


def validate(notebook):
    text = json.dumps(notebook, ensure_ascii=False)
    for entry in notebook['cells']:
        if entry['cell_type'] == 'code':
            compile(''.join(entry['source']), entry['id'], 'exec')
            assert not entry['outputs'] and entry['execution_count'] is None
    codes = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
    assert list(codes) == ['install', 'gpu', 'rtc', 'forward', 'stop']
    assert codes['rtc'].count('output.register_callback(') == 1
    assert codes['forward'].count('output.register_callback(') == 1
    assert 'dive.rtc_offer_' in codes['rtc'] and '_guard_vp8_padding()' in codes['rtc']
    assert 'dive.rtc_fwd_' in codes['forward'] and codes['forward'].startswith(OPT_IN)
    assert textwrap.dedent(codes['forward'][len(OPT_IN):]).strip() == read(ROOT / 'forward_colab.py').strip()
    for filename in ('backend.py', 'colab.py'):
        assert read(ROOT / filename).strip() in codes['rtc']
    assert read(MINI / 'gpu.py') in codes['gpu']
    assert 'def stage_frame(' in codes['gpu'] and 'async def stage_audio(' in codes['rtc']
    assert 'batch_audio = True' in codes['rtc'] and 'class LiveAction:' in codes['gpu']
    assert not any(term in text for term in ('42193', 'dive.turn', 'DIVE-PAIR', 'DIVE-HELLO', 'USB'))
    assert not re.search(r'(?i)(?:hf_[a-z0-9]{20,}|sk-[a-z0-9_-]{20,}|BEGIN [A-Z ]*PRIVATE KEY|'
                         r'[0-9a-f]{64}:[0-9a-f]{32}:[clft]|Bearer\s+[a-z0-9._-]{12,})', text)
    # Allow only the pinned public revision and the exact numeral normalization table.
    assert set(re.findall(r'(?<![a-z0-9])[a-f0-9]{16,}(?![a-z0-9])', text, re.I)) == {
        'fb09628e98b1f55d8d5b863e0eccfcdd11bff499', '0012234567890123456789'
    }


def main():
    setup, gpu = gpu_cells()
    rtc = RESET + '\n' + read(ROOT / 'backend.py') + '\n' + read(ROOT / 'colab.py')
    forward = OPT_IN + textwrap.indent(read(ROOT / 'forward_colab.py'), '    ')
    cells = [
        cell('overview', INTRO),
        cell('install-info', '## 1　安装依赖和下载固定版本权重\n\n加载时会执行[固定版本的 OpenBMB 模型代码](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499)。'),
        cell('install', SETUP + '\n' + setup, True),
        cell('gpu-info', '## 2　启动模型\n\n等待出现「模型已就绪」及 GPU 信息。连接期间请勿重复运行本格。'),
        cell('gpu', gpu, True),
        cell('pair-info', PAIR),
        cell('rtc', rtc, True),
        cell('forward-info', FORWARD),
        cell('forward', forward, True),
        cell('stop-info', '## 5　仅结束时运行\n\n先在手机上停止测试。运行下方单元会关闭可选的转发套接字、断开 WebRTC 并终止模型进程，随后关闭本机配对弹窗并在终端按 Ctrl+C。最后在 Colab 断开并删除运行时。'),
        cell('stop', STOP, True),
    ]
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                    metadata=dict(accelerator='GPU', colab=dict(gpuType='L4'),
                                  kernelspec=dict(name='python3', display_name='Python 3', language='python')))
    validate(notebook)
    output = ROOT / 'Dive-WebRTC.ipynb'
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    validate(json.loads(read(output)))
    print(f'{output.name}: verified 5 code cells, GPU worker, WebRTC and opt-in forwarding')


if __name__ == '__main__':
    main()
