"""Only exchange SDP with the paired phone. Execute on the existing Colab."""
import secrets
from google.colab import output
from IPython.display import Javascript, JSON, display

def _direct_answer(sdp):
    if (not isinstance(sdp, str) or not 0 < len(sdp) <= 65536 or '\x00' in sdp
            or not sdp.startswith('v=0') or ' typ relay' in sdp
            or sorted(x.split(' ',1)[0] for x in sdp.splitlines() if x.startswith('m=')) !=
               ['m=application','m=audio','m=video']):
        return JSON(dict(type='error'))
    try:
        async def direct():
            backend = _rtc_host.backend
            if backend.serial.locked() or not backend.stun:
                raise RuntimeError('busy or missing STUN')
            reply = await backend.answer(sdp, use_stun=True)
            if ' typ relay' in reply:
                raise RuntimeError('unexpected relay')
            return reply
        return JSON(dict(type='answer',sdp=_rtc_host.call(direct(),28)))
    except Exception:
        return JSON(dict(type='error'))

def pair_qwen_direct():
    callback = 'dive.qwen_direct_'+secrets.token_hex(10)
    output.register_callback(callback, _direct_answer)
    display(Javascript(_DIRECT_WIDGET.replace('__RTC_CALLBACK__',callback)))

_DIRECT_WIDGET=r"""
const b=document.createElement('button'), s=document.createElement('p');
document.body.append(b,s);b.innerText='配对 Dive 直连（仅信令）';
b.style.cssText='padding:10px 20px;background:#1161ee;color:white;border:none;border-radius:23px';
const host='http://127.0.0.1:42194';let w,t;
b.onclick=()=>{
 clearInterval(t);
 if(w&&!w.closed){w.focus();return;}
 w=window.open(host+'/','_blank','popup,width=540,height=440');
 s.innerText=w?'正在打开本机配对页':'请允许此窗口打开配对页';
 let n=0;
 t=setInterval(()=>{
   if(!w||w.closed||n++>48){clearInterval(t);s.innerText='请重新打开配对页';return;}
   w.postMessage('DIVE-RTC-HELLO',host);
 },250);
};
window.addEventListener('message',async e=>{
 if(e.origin!==host||e.source!==w||typeof e.data!=='string'||e.data.length>131072)return;
 if(e.data==='DIVE-RTC-PAIR'){clearInterval(t);s.innerText='请输入本机临时配对码';return;}
 if(e.data==='DIVE-RTC-READY'){s.innerText='已配对，正在等待 WebRTC 连接';return;}
 if(e.data==='DIVE-RTC-CLOSED'){s.innerText='本机配对已断开';return;}
 let m;try{m=JSON.parse(e.data)}catch{return;}
 if(m.type!=='offer'||!/^[0-9a-f]{24}$/.test(m.id)||typeof m.sdp!=='string'||m.sdp.length>65536)return;
 const src=e.source;
 try{
   let r=(await google.colab.kernel.invokeFunction('__RTC_CALLBACK__',[m.sdp],{})).data['application/json'];
   if(!r||r.type!=='answer'||typeof r.sdp!=='string')throw Error();
   src.postMessage(JSON.stringify({type:'answer',id:m.id,sdp:r.sdp}),host);
   s.innerText='已交换连接信息。用 rtc_stats() 查看实际收帧。';
 }catch{
   src.postMessage(JSON.stringify({type:'error',id:m.id}),host);s.innerText='协商失败，请检查运行时';
 }
});
google.colab.output.setIframeHeight(126,true);
"""
pair_qwen_direct()
