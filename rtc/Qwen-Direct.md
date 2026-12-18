# Dive · 文字指令直连独立 GPU

适用于已有常驻 Qwen 推理进程、且具备固定公网 IPv4 入口的远端 Linux GPU。手机直接向这台机器发起 HTTPS 配对和 WebRTC 连接。屏幕通过 VP8 视频传输，文字指令、动作和回执共用有序数据通道。服务端通过本机 Unix 套接字连接已有推理进程。全程不需要 Mac 转发媒体，不使用 TURN。

**验证范围**　独立 GPU 入口已通过本机回环测试，尚未验证小米与真实公网 GPU 的直连。Android 的兼容性已按当前客户端源码核对。

## 先确认使用哪条路径

| 配对类型 | 信令与媒体路径 | 可以据此判断什么 |
| --- | --- | --- |
| `d` 云 GPU · 直连 | 本文的 `qwen_direct.py`。手机直接访问 GPU 的固定 HTTPS 和 UDP 端口 | 会话中用 `direct_verified` 核对实际选中的 ICE 候选对 |
| `c` Colab · 直连 | `qwen_signal.py` 通过本机配对页和 Colab 网页交换连接信息，手机和 Colab 尝试用 ICE 直通 | 交换成功只说明信令已通。还要检查 ICE 和收帧情况 |
| `f` Colab · 加密转发 | Mac 转发加密 WebRTC 数据包 | 这条路径的收帧与动作结果不能用来评估 `d` |

本轮小米在同一 Wi-Fi 下连接 Colab，四次均在 ICE 检查阶段失败。四轮均未使用本文的独立 GPU 入口。详见[小米实测](Xiaomi-092.md)。即使 Colab 能访问公网，或 STUN 返回了映射地址，也不能据此假定它有固定、可入站的 HTTPS 和 UDP 端口。

## 远端条件

- 已加载模型的进程正在用 `continuous_bind` 监听 `dive_context.sock`。启动器和推理进程使用同一个 Linux 用户，套接字权限为 `0600`，且启动器能直接访问它。启动器只探测监听状态，不下载权重、不启动模型。
- 在同一目录准备 `qwen_direct.py`、`server.py`、`backend.py`、`qwen_continuous.py`。使用已装好接收器依赖的 Python 环境。测试版本为 Python 3.12、aiortc 1.17.2、aioice 0.15.1。固定端口和候选对校验依赖这些版本的 ICE 接口。
- 在云安全组和主机防火墙中，允许手机的 HTTPS 出口 IPv4 访问 TCP 42204，允许手机的 UDP 出口 IPv4 与 UDP 42205 双向通信。两个出口可能不同。启动器不会修改防火墙。

| 云 GPU 的网络 | `--host` | `--bind` |
| --- | --- | --- |
| 网卡直接持有公网 IPv4 | 该公网地址 | 省略 |
| 云平台固定一对一映射 | 对外公布的公网 IPv4 | 实际网卡上的 RFC 1918 私网 IPv4 |

映射模式要求外部和内部的 TCP、UDP 端口号分别保持一致，并保留手机来源 IPv4。证书、配对串和 ICE 应答都公布公网地址。仅能转发 HTTPS 的代理无法承担 WebRTC 视频和数据通道。

## 启动和配对

在远端的 `rtc` 目录下用 Bash 执行。按提示输入现有地址和套接字路径。以下示例使用默认端口和 30 分钟服务期限。

```bash
read -r -p 'GPU 公网 IPv4  ' GPU_PUBLIC
read -r -p '固定映射的私网 IPv4，公网网卡留空  ' GPU_BIND
read -r -p '手机 HTTPS 公网出口 IPv4  ' PHONE_HTTPS
read -r -p '手机 UDP 公网出口 IPv4，与 HTTPS 相同则留空  ' PHONE_UDP
read -r -p '远端 dive_context.sock 的绝对路径  ' WORKER_SOCKET
PAIR_DIR=$(mktemp -d) || exit 1
printf '配对文件  %s/dive.pair\n' "$PAIR_DIR"
python3 qwen_direct.py --remote-linux-gpu \
  --host "$GPU_PUBLIC" --bind "${GPU_BIND:-$GPU_PUBLIC}" \
  --phone "$PHONE_HTTPS" --phone-udp "${PHONE_UDP:-$PHONE_HTTPS}" \
  --context-socket "$WORKER_SOCKET" --pair-file "$PAIR_DIR/dive.pair" \
  --port 42204 --udp-port 42205 --minutes 30
```

1. 等待终端出现 `READY | d`。从提示的私有文件中取出完整六段配对串，安全传给自己的手机。配对串含临时令牌和证书指纹，请勿贴到聊天或公开日志。
2. 在 Dive 首页点「配对」。已有配对时点「管理 → 更换后端」。粘贴后点「使用」，匹配到配置会显示「云 GPU · 仅直连」。等到「已确认直连」后再核对服务端统计。
3. 在 Android 14 或更高版本上开启 Dive 无障碍服务。点「输入指令并共享屏幕」，输入可在屏幕上核对的任务，点「共享屏幕并开始」并确认系统投屏。切换应用后仍会共享整个屏幕，建议先隐藏私人通知。
4. 这个入口使用文字和画面。Android 待机协商保留音频描述，服务端把音轨设为 `inactive`，手机在文字模式下不挂麦克风。请用全屏文字任务验证。

## 如何确认直连

在会话仍连接时查看服务端的 `MEASURE` 日志。

| 检查项 | 预期 |
| --- | --- |
| 实际连接 | `ice_state` 为 `completed`，`direct_verified` 为 `true`，`udp_port` 与配置一致 |
| ICE 路径 | `selected_local` 为 `host` 或 `srflx`，分别对应公网网卡和固定映射。`selected_remote` 为 `host`、`srflx` 或 `prflx`。两端都拒绝 `relay` |
| 传输 | 共享并切换画面时 `video`、`prepared` 增长，`audio` 保持 0 |
| 推理与执行 | 下达任务后观察 `injections`、`decode_tokens`、`actions` 和 `acks`。回执表示手机受理情况，结果以目标界面为准 |

手机会尝试 STUN。即使手机没有公布可用的公网候选，服务端仍可通过允许来源发来的 ICE 检查发现实际端口，此时 `selected_remote` 可以是 `prflx`。仅看到 `OFFER`、`ANSWER` 或候选数量不能证明媒体直通。

若 HTTPS 已通但 30 秒内未连上，检查 UDP 出口地址、端口映射和防火墙。固定端口被占用时协商失败，不会换用临时端口或中继。手机切换网络导致出口地址变化时，更新允许来源并重新配对。

点手机浮窗停止键结束共享。在远端按 Ctrl+C 或等待服务期限结束，启动器会清理本次配对文件。服务期限可设 1 至 120 分钟。常驻推理进程和云实例会继续运行。

## 离线验证依据

在完整工程的 `rtc` 目录运行 `python3 -B -m unittest test_qwen_direct -v`。七项测试只使用本机回环、合成画面和脚本化推理接口。其中两项分别覆盖以下场景。

- 固定映射测试使用两个回环地址，核对证书指纹、访问令牌、配对文件和应答中的公布地址。测试端将应答地址替换为实际监听地址，保留端口、ICE 凭据和 DTLS 指纹，确认数据通道能打开。这只模拟地址转换，未穿越云平台 NAT。
- 手机只公布私网地址时，回环测试通过入站检查选中 `host` 与 `prflx`，发送合成视频和文字，收到脚本化点击动作。该测试不测量公网延迟或真实模型准确率。


## 使用原有 Colab 尝试直连

保留 [Colab 文字接收器](Dive-Text.md) 和已加载的模型。以下是 `c` 路径，Mac 只承担信令。先在 Mac 的 `rtc` 目录用装有 `requirements-signaling.txt` 中依赖的环境执行以下命令。两台设备需要能通过局域网互访。

```bash
read -r -p 'Mac 局域网 IPv4  ' MAC_IP
read -r -p '手机局域网 IPv4  ' PHONE_IP
PAIR_DIR=$(mktemp -d) || exit 1
printf '配对文件  %s/direct.pin\n' "$PAIR_DIR"
python3 server.py --cloud --host "$MAC_IP" --phone "$PHONE_IP" --port 42205 \
  --minutes 30 --pair-file "$PAIR_DIR/direct.pin"
```

1. 在已有 `_rtc_host` 的 Colab 中运行 `qwen_signal.py` 的内容，单击其输出中的配对按钮。仅在该按钮打开的本机 42194 窗口输入本次终端显示的临时短码。保留这两个窗口。
2. 在手机里使用本次 `direct.pin` 的完整内容配对。
3. 查看手机中的真实候选对和 `_rtc_host.stats()` 中的帧计数。若网络路径不通，测试终止，不切换转发。已知 Colab 只有一张 IPv4 网卡时，可在测试会话之间运行 `qwen_public_ice.py` 的定义，调用 `use_public_ice(_rtc_host.backend)` 排除私网与 IPv6 候选，或调用 `fixed_public_ice(_rtc_host.backend, 42205)` 在云端选择固定 UDP 端口再经 STUN 取映射。用 `reset_public_ice(_rtc_host.backend)` 恢复默认协商方式。设置固定端口并不会让云平台自动开放入站流量。
4. 测试结束后关闭独立测试连接，停止 Mac 上的临时信令进程。无需释放 GPU。切换到另一台服务器需重新配对。
