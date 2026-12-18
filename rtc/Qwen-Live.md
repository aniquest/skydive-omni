# Dive 0.9.2 · 准备 Qwen 云端接收器

全屏使用[文字指令和持续视觉上下文](Dive-Text.md)。同一指令的画面可在解码中追加，回执前可生成下一步候选。模型在 Colab 运行。已有接收器时直接按文字模式说明加载 `Dive-Continuous-092b.zip`，无需重复启动下列混合接收器。

## 连接选择

| 配对 | 如何建立 | 如何验证 |
| --- | --- | --- |
| `c` Colab 直连 | Mac 和网页只交换信令，手机尝试通过 UDP 直达 Colab | 核对 ICE 状态、数据通道和实际收帧。交换完连接信息仍可能无法连通 |
| `f` Colab 加密转发 | Mac 和网页还转递加密 WebRTC 包，手机和 Colab 解码 | 保持配对窗口和 Colab 页面可用。转发结果不能用于判断直连速度 |
| `d` 独立 GPU 直连 | 手机直接向有固定公网入口的远端 Linux GPU 协商并传输，无需 Mac | 按 [Qwen 独立 GPU 指南](Qwen-Direct.md) 检查选中的 ICE 候选对 |

## 复用已经加载权重的 Colab

使用 Colab 中已加载 Qwen 的原有 GPU 工作进程。步骤依赖该笔记本的 `D`、`p`、`submit`、`logtail`，以及工作进程中的 `medium` 和 `setup` 函数。单独上传接收端代码无法替代推理进程。若同一笔记本已处于就绪状态，保留当前接收器即可。仅在准备新的接收器时按下列方式操作。

1. 在运行时安装 `aiortc==1.17.2`、`av==19.1.0`、`faster-whisper` 和 `opencc-python-reimplemented==0.1.7`。把工程的 `backend.py`、`forward_colab.py` 和 `qwen_peer.py`、`qwen_client.py`、`qwen_live.py`、`qwen_actions.py`、`qwen_worker_job.py`、`qwen_policy_job.py`、`qwen_context_job.py`、`qwen_continuous.py`、`qwen_signal.py`上传至 Colab 的 `/content`。所有模型仅在云端运行。
2. 在同一个笔记本执行下列代码，让已加载权重的工作进程提供本机套接字。重复绑定时复用已有的方块前缀。

```python
from pathlib import Path
root = Path('/content')
assert p.poll() is None
src = (root/'qwen_worker_job.py').read_text() + '\n' + (root/'qwen_policy_job.py').read_text()
src += '\n' + (root/'qwen_context_job.py').read_text()
submit('dive_bind.py', src + """
if 'dive_act' not in globals():
    dive_act, dive_release = await setup(refine=True)
await dive_bind(D/'qwen.sock', medium, dive_act, dive_policy)
dive_ctx_server = await continuous_bind(D/'dive_context.sock')
print('CONTEXT GPU READY', flush=True)
""")
```

3. 通过 `logtail(200)` 确认同时看到 `DIVE QWEN socket ready` 和 `CONTEXT GPU READY`，再执行下面的单元。混合接收器还会为旧版语音测试加载 Whisper。全屏文字路径不调用语音识别。对已连接的手机不要重复启动接收端。

```python
import sys
sys.path.insert(0, str(root))
from qwen_live import load_live_host
_rtc_host, q = load_live_host(D/'qwen.sock')
rtc_stats, rtc_close = _rtc_host.stats, _rtc_host.close
# 加密转发用 forward_colab.py，Colab 直连用 qwen_signal.py，二选一
pairing = 'forward_colab.py'
exec((root/pairing).read_text())
```

4. 按 [Mac 信令说明](README.md) 选择对应的命令。直连使用 A 的 `--cloud` 和上面单元生成的「配对 Dive 直连（仅信令）」按钮。加密转发使用 B 的 `--cloud --forward` 和转发配对按钮。无需运行旧 MiniCPM 单元。切换方式要重新配对，勿把配对码保存在笔记本里。

在手机上点「输入指令并共享屏幕」。用 `rtc_stats()` 查看视频、上下文及回执[各项计数](Dive-Text.md)。仅有待机连接时没有画面，提交任务后才建立推理上下文。若有画面但无推理，检查 `p.poll() is None`、`dive_context.sock` 和 `CONTEXT GPU READY`。执行 `rtc_close()` 仅停 WebRTC 接收器，模型和 Colab GPU 仍占用资源。
