# Dive 0.9.2 · 文字操作与持续画面

在已配对的小米上点「输入指令并共享屏幕」。可以先写任务，再点「共享屏幕并开始」并确认 Android 录屏授权。也可以留空，等目标应用在前台时点浮窗键盘。打开键盘会中断旧任务，取消输入也不会恢复旧任务。点发送或输入法的发送键交给模型，点浮窗停止键或系统通知结束。一次最长 90 秒。

用户输入的任务和整个屏幕通过 WebRTC 发往配对的 Colab。切换应用仍会共享。手机侧使用无障碍服务，模型可能点错。建议先隐藏私人通知。全屏模式不申请麦克风，不挂音轨，等待期间不发送静音包。语音启动器、视听测试和随机方块仍有各自的独立入口。使用测试设备，避免高影响操作。

## 一条指令如何持续运行

1. 手机通过有序 WebRTC 数据通道发送文字、页面版本和回执，接收动作。画面使用 VP8 视频。待机协商保留音频描述，握手中的 `step=400` 只为兼容旧协议。文字路径没有音频分片时钟。
2. 每条非空指令打开一个 Colab 内部的双向 Unix 套接字。AsyncLLM 为它保留视觉和生成两个缓存块。接收端对静止画面去重，处理不过来时只留最新待处理帧。变化画面可以在生成词元之间写入视觉块，后续解码同时读取两个块。上下文接近上限时可替换视觉块并保留任务和输出历史。输入新任务会结束原上下文。
3. 模型把多步目标拆成连续的工具调用，每生成一个完整 JSON 数组就可交给接收端检查。上一步发出后模型可立即预测，旧画面上的草稿不会执行。新页面的候选可以提前完成。接收端一次只下发一条待确认动作，收到匹配的 `seq` 和 `rev` 回执后再核对当前画面。成功回执只表明 Android 受理，目标完成情况要看实际界面。
4. 手机在派发前发现同一任务的页面版本已变化，会返回 `applied=false, stale=true`。云端丢弃提前候选并在原上下文重算。普通拒绝结束当前任务，避免重放可能只完成了一部分的操作。同屏键盘可合并为一条 `keys` 调用，手机把按键串拆为 2 至 32 个按键，先核对全部目标再按顺序操作，保留重复键。整组只回一次 ACK。
5. 视觉注入、模型解码和手机执行频率各自独立。持续推理没有固定的 10 FPS 保证。界面动画、遮挡、缺少可访问控件或模型误判仍可能造成等待或误点。

## 在已有 Colab 会话升级

已有 [Qwen 接收器](Qwen-Live.md) 和常驻 AsyncLLM 进程时使用下列步骤。先停止手机正在执行的任务，保留 Colab 运行时。需要笔记本变量 `p`、`D`、`submit`、`logtail`、`_rtc_host` 及原有模型助手函数。首次准备接收器请先按链接中的步骤操作。独立 Linux GPU 另见 [Qwen 直连](Qwen-Direct.md)。

把 `Dive-Continuous-092b.zip` 上传到 Colab 的 `/content`。也可从当前版本的 `rtc` 目录打包以下五个文件，归档内不带目录层级。

```sh
zip -j Dive-Continuous-092b.zip backend.py qwen_deploy.py qwen_continuous.py qwen_policy_job.py qwen_context_job.py
```

在笔记本执行下面的单元。它会替换工作进程里原有的测试或持续推理监听器。

```python
import asyncio
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

assert p.poll() is None and not _rtc_host.backend.serial.locked()
bundle = Path('/content/Dive-Continuous-092b.zip').read_bytes()
helpers = {}
with ZipFile(BytesIO(bundle)) as archive:
    exec(archive.read('qwen_deploy.py'), helpers)
worker, TextBackend, Flow, Client = helpers['text_modules'](bundle)
submit('dive_context.py', worker + """
if 'sim_server' in globals():
    sim_server.close()
    await sim_server.wait_closed()
if 'dive_ctx_server' in globals():
    dive_ctx_server.close()
    await dive_ctx_server.wait_closed()
dive_ctx_server = await continuous_bind(D/'dive_context.sock')
print('CONTEXT GPU READY', api.engine.max_seq_len, flush=True)
""")
```

通过 `logtail(120)` 确认出现 `CONTEXT GPU READY` 后执行下一单元。合成白图用于确认视觉输入进入上下文，不会下发到手机。

```python
from PIL import Image
client = Client(D/'dive_context.sock')
ch = await client.open(1, '打开时钟')
try:
    await ch.send(dict(op='frame', frame_id=1, version=1, rev=1),
                  Image.new('RGB', (360, 780), 'white'))
    msg = await asyncio.wait_for(ch.recv(), 5)
    assert msg.get('injections') == 1 and msg.get('ctx_tokens', 0) > 0
finally:
    await ch.close()
print(_rtc_host.call(helpers['activate_text'](_rtc_host, TextBackend, Flow, client), 8))
b = _rtc_host.backend
```

看到 `CONTINUOUS READY` 后回到 Dive 重新连接。原配对有效时可以复用原窗口。通过 `_rtc_host.stats()` 查看会话。

| 观察项 | 判断方式 |
| --- | --- |
| 媒体 | `video` 是收到的帧数，`prepared` 是完成 RGB 转换的次数。文字模式 `audio` 应为 0 |
| 同一指令 | 对照 `active_iid`、`ctx`、`injections`、`decode_tokens`。用 `context_rollovers` 核对视觉块是否更换 |
| 解码中注入 | `during_decode` 增加说明生成动作期间写入了新的视觉输入 |
| 回执前重叠 | 对照 `prev_seq`。工作进程在获知回执前注入的帧、解码的词元和完成的候选分别计入 `pre_ack_frames`、`pre_ack_tokens` 和 `pre_ack_candidates`。词元可能来自草稿 |
| 执行 | `actions`、`acks`、`accepted`、`rejected` 和 `stale` 分别记录下发、回执、受理、拒绝和过期情况。过期也包括云端丢弃的候选 |

## 旧版 0.8.0 小米实测 · 2026-12-17

全屏通过用户授权的 Android MediaProjection 和无障碍执行。两段会话各 90 秒。手机日志记录六条非空指令，第一条有效动作回到手机的中位时间为 1034 毫秒，范围 822 到 1342 毫秒。九条动作的云端决策耗时中位数为 276 毫秒。两者统计对象不同，不能直接相减归因。六条动作 Android 受理，两条未执行，另有一条到达时页面版本已经变化，关联时间戳年龄 3528 毫秒。第二段会话后前台是小米计算器。未保存指令、录音或屏幕，无法从回执计算实际任务成功率。

独立测试应用使用同一个 WebRTC 文字协议，发送自己绘制的原生控件区域，用控件状态判分。修复过输出格式不一致和重复点击后，最后一轮「先点击下一页，然后点击上海」依次于 768、1673 毫秒成功更新控件，另一条「请点击列表里的第二个城市」在重新打乱后于 701 毫秒正确选中深圳。三次点击云端决策耗时 107、105、105 毫秒。初次建立连接与预热时间另计。测试页成绩不代表任意第三方应用的准确率。
