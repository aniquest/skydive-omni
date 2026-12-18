# @title Dive · 加密 UDP 转发，浏览器只交换连接信息
# Run after qwen_signal.py and qwen_public_ice.py on the existing Colab.
# Unlike direct ICE, the far endpoint presented to the phone is always a relay.
import secrets
from google.colab import output
from IPython.display import Javascript, JSON, display

def _udp_forward_answer(sdp):
    try:
        session=_rtc_host.backend
        if (session.serial.locked() or session.signaling.locked() or not session.stun
                or not isinstance(sdp,str) or len(sdp)>65536 or not sdp.startswith('v=0')
                or 'a=candidate:dive ' not in sdp or ' typ relay' in sdp):
            raise ValueError()
        offer=public_sdp(sdp)
        reply=_rtc_host.call(session.answer(offer,use_stun=True),25)
        return JSON(dict(type='answer',sdp=public_sdp(reply)))
    except Exception:
        return JSON(dict(type='error'))

def pair_udp_forward():
    key='dive.udp_forward_'+secrets.token_hex(12)
    output.register_callback(key,_udp_forward_answer)
    widget=(_DIRECT_WIDGET.replace('__RTC_CALLBACK__',key).replace('42194','42197')
            .replace('配对 Dive 直连（仅信令）','配对 Dive 加密 UDP 转发')
            .replace('已交换连接信息。用 rtc_stats() 查看实际收帧。','已交换连接信息。Mac 转发加密 UDP，浏览器不转发媒体。'))
    display(Javascript(widget))

pair_udp_forward()
