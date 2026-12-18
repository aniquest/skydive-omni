# Dive 的 Colab 加密 UDP 转发

保留 Colab 上的模型、原 Android 客户端和手机无障碍设置。手机无法直接与 Colab 协商成功时，可以明确选择这条路径。它在手机上始终显示「Colab · 加密转发」，配对类型为 `f`。原有 `c` 和 `d` 路径不自动切换。

## 连接关系

- 手机与 Mac 上的 HTTPS 服务核对临时配对凭据。浏览器和 Colab 网页只负责交换 WebRTC 会话描述，建立和重新建立连接时需要保持配对窗口正常。
- Mac 从手机的本地 UDP 端口接收 WebRTC 包，经系统默认出口发往本次 Colab 候选地址，反向同理。仅使用一个已配对手机端点和一个已协商云端端点。Mac 可见地址、信令、握手、长度和时序，不持有手机与 Colab 间的媒体解密密钥，不做模型推理。
- 手机和 Colab 仍然协商 ICE、DTLS、SRTP 和数据通道。Colab 在 GPU 实例内解码画面、处理指令、生成动作。新路径将旧版网页中频繁提交的媒体批次移到 UDP，手机依然依赖 Mac。
- 每次协商的包转发窗口最长 180 秒。单独的服务期限决定能否重新协商。全屏文字会话沿用原有时限。网络变化或服务到期时需重新配对。

## 复用现有会话

先按 [Dive-Text.md](Dive-Text.md) 准备已加载模型的 Colab 接收器。保留现有 `_rtc_host`、`_DIRECT_WIDGET` 和 `public_sdp`。后两个定义来自 `qwen_signal.py` 和 `qwen_public_ice.py`，如果缺少，可在笔记本执行这两个文件的定义，跳过末尾单独调用的 `pair_qwen_direct()`。再执行 `qwen_udp_pair.py` 的内容。不要启动旧模型或同时占用当前手机会话。

在 Mac 的 `rtc` 目录，使用已安装 `requirements-signaling.txt` 的 Python 3.12 环境，运行下列 Bash 命令。两端需能在同一局域网互访，Mac 需要能向 Colab 双向收发 UDP。

```bash
read -r -p 'Mac 的局域网 IPv4  ' MAC_IP
read -r -p '小米的局域网 IPv4  ' PHONE_IP
PAIR_DIR=$(mktemp -d) || exit 1
printf '临时配对文件  %s/dive.pin\n' "$PAIR_DIR"
python3 udp_forward_server.py --host "$MAC_IP" --phone "$PHONE_IP" \
  --port 42208 --minutes 30 --pair-file "$PAIR_DIR/dive.pin"
```

1. 在 Colab 点「配对 Dive 加密 UDP 转发」。确认弹出的本机窗口地址为 `http://127.0.0.1:42197/`，输入终端显示的临时 16 位短码。看到 `RTC signaling linked` 后继续。
2. 手机首页点「管理 → 更换后端」。把本次私有配对文件中的完整配对串交给自己的手机，确认「同意加密转发」。配对串和短码均不应写入报告和公共日志。
3. 核对手机显示「已确认加密转发」。Mac 日志 `UDP_FORWARD` 的 `stun_both` 与 `dtls_both` 应为真。仅 `active=true` 无法证明握手成功。通过 `_rtc_host.stats()` 核对 Colab 收帧和动作。用随机方块时只发送画板和静音，整屏共享和文字指令要另行授权并验证。
4. 退出时停止共享，在启动终端按 Ctrl+C 可结束配对服务并清理临时配对文件。Colab 运行时保持运行。
