# Dive 直连独立 Linux GPU

**仅在你指定的远程 Linux GPU 实例上运行。此路径尚未在真实公网 GPU 和手机之间验证。** 单测使用模拟进程，不代表实际延迟或直连成功率。启动后，手机直接与该实例交换 HTTPS 信令、WebRTC 音视频和动作。Mac、Colab 页面和 TURN 均不参与。此路径不会自动回退到其它后端。

## 运行条件

- 只在自己控制的专用实例上操作，建议使用 NVIDIA L4 或更高、至少 24 GB 显存，驱动支持 CUDA 12.8，使用独立 Python 3.11 环境。GPU 实例和公网流量可能单独收费。
- 实例的网卡上必须直接配置一个手机可访问的独立公网 IPv4。仅有外部 NAT 映射、负载均衡器或端口转发的实例不符合本版要求。在远端用 `ip -4 addr` 检查。容器的网络命名空间也必须能看到该地址。
- 远端应已有可信的 [MiniCPM-o 4.5 完整快照](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499)，包含权重、配置、分词器和模型代码，目录固定为 `/content/minicpm45`。工作进程会执行快照中的 Python 代码，请先核对来源。启动器要求现成文件，设置 Hugging Face 和 Transformers 离线模式，不下载模型。
- 在云安全组和系统防火墙中允许手机访问 HTTPS 信令端口，默认为 TCP 42204。WebRTC 另需双向 UDP，aiortc 由操作系统分配临时端口。远端用 `cat /proc/sys/net/ipv4/ip_local_port_range` 查看端口范围。优先把入站规则限定到手机当前公网出口，关闭与测试无关的服务，不要向所有来源开放整个临时端口段。运营商可能对 HTTPS 和 UDP 采用不同出口。服务不会修改网络或防火墙。

## 在远端启动

把工程的 `rtc/` 和 `mini/` 以原相对路径放在远端。在专用环境中准备与工程匹配的依赖。下列安装命令会下载软件包，不下载权重。已有环境可以跳过安装。

```sh
cd Dive/rtc
python3.11 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
.venv/bin/python -m pip install -r requirements-signaling.txt aiortc==1.17.2 aioice==0.15.1 av==19.1.0 torch==2.8.0 transformers==4.51.0 'huggingface_hub>=0.31,<1' 'minicpmo-utils[all]==1.0.6' accelerate soundfile librosa einops 'pillow>=10.1' scipy 'numpy<2.3'
```

只在远端终端执行以下命令，按提示输入真实地址。参数 `--phone` 限制 HTTPS 请求来源，需要使用手机公网出口地址。它不控制 UDP，仍需配置防火墙。

```sh
printf '服务器网卡上的公网 IPv4  '
read -r GPU_IP
printf '手机的 HTTPS 公网出口 IPv4  '
read -r PHONE_IP
.venv/bin/python gpu_direct.py --remote-linux-gpu --host "$GPU_IP" --phone "$PHONE_IP" --minutes 30
```

1. 等待模型就绪并出现 `READY | d`。将终端中的完整长配对串安全地传给自己的手机。它包含证书指纹和临时访问凭据，不要分享、截图或写入公共日志。若终端会被记录，使用 `--pair-file` 指向自己私有目录下一个尚不存在的文件，服务将以仅本人可读写的权限创建它。
2. 在支持 `d` 类型的新版 Dive 中选择「配对」或「更换后端」，粘贴长串。先跑「视听测试 → 样例测试」。全屏实测仍由你在手机上授权，整个屏幕和麦克风原声将发送给该实例，模型可对当前页面执行操作。
3. 查看 `MEASURE`。正常时 `local_udp.host` 至少为 1，表示服务器公布了 UDP 候选。实际连通还要看 `ice_state` 和 `video`、`audio` 计数是否增长。配对成功但无媒体时，检查手机 UDP 策略、服务端防火墙和两端时钟。屏幕帧率与模型处理频率不同，当前按 400 毫秒一块向同一模型提交原声和最新画面。
4. 测完在手机点「停止」，然后在远端前台终端按 Ctrl+C 关闭信令和模型进程。配对期限为 1 至 120 分钟，期限到达也会结束服务。测试结束后撤回临时防火墙规则，并在云平台手动停止或释放实例以免继续计费。
