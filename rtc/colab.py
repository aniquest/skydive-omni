"""Execute inside the existing Colab kernel after loading the text-mode GPU worker."""
import asyncio
import secrets
import threading
from concurrent.futures import TimeoutError as FutureTimeout
from google.colab import output
from IPython.display import Javascript, display, JSON
if 'Backend' not in globals():
    from backend import Backend
if callable(globals().get('rtc_close')):
    rtc_close()
if not callable(globals().get('turn')) or 'worker' not in globals() or worker.poll() is not None:
    raise RuntimeError('请先启动同一内核内的 GPU 工作进程和 turn 函数')


class Existing:
    broken = False
    streaming = True
    batch_audio = True

    async def start(self):
        if worker.poll() is not None:
            raise RuntimeError('GPU 工作进程未运行')

    async def stage(self, sid, jpeg):
        if self.broken:
            raise RuntimeError('模型连接中断')
        await asyncio.to_thread(stage_frame, sid, jpeg)

    async def stage_audio(self, sid, seq, pcm):
        if self.broken:
            raise RuntimeError('模型连接中断')
        await asyncio.to_thread(write_packet, dict(kind='audio', sid=sid, seq=seq, pcm=pcm))

    async def ask(self, sid, seq, on_event=None, **fields):
        if self.broken:
            raise RuntimeError('模型连接中断')
        packet = dict(sid=sid,seq=seq,**fields)
        loop = asyncio.get_running_loop()
        def forward(event):
            if not self.broken:
                loop.call_soon_threadsafe(on_event, event)
        try:
            call = asyncio.to_thread(turn, packet, forward) if on_event is not None else asyncio.to_thread(turn, packet)
            reply = await asyncio.wait_for(call, 50 if not seq else 10)
            row = reply.data
            if (not isinstance(row,dict) or row.get('sid')!=sid or type(row.get('seq')) is not int
                    or row['seq']!=seq or row.get('ready') is False):
                raise ValueError
        except BaseException:
            self.broken = True
            raise
        if row.get('error'):
            raise RuntimeError('推理失败')
        return row

    async def close(self):
        # The notebook owns the worker and may reuse it after RTC is disconnected.
        pass


class _RtcHost:
    def __init__(self):
        self.loop=asyncio.new_event_loop()
        self.thread=threading.Thread(target=self._run,name='Dive-RTC',daemon=True)
        self.thread.start()
        self.backend=Backend(None,step=400,stun='stun:stun.l.google.com:19302')
        self.backend.model=Existing()
        self.call(self.backend.start(),10)
        self.callback='dive.rtc_offer_'+secrets.token_hex(8)
        output.register_callback(self.callback,self.answer)

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        self.loop.close()

    def call(self,coroutine,seconds):
        future=asyncio.run_coroutine_threadsafe(coroutine,self.loop)
        try:
            return future.result(timeout=seconds)
        except FutureTimeout:
            future.cancel()
            raise

    def answer(self,sdp):
        # This callback takes exactly one offer, no command names or Python code.
        if (not self.thread.is_alive() or not isinstance(sdp,str) or len(sdp)>65536
                or not sdp.startswith('v=0') or '\x00' in sdp):
            return JSON({'type':'error'})
        lines=sdp.splitlines()
        if (lines[0]!='v=0' or any(len(line)<2 or line[1]!='=' for line in lines)
                or sorted(line.split(' ',1)[0] for line in lines if line.startswith('m='))!=
                ['m=application','m=audio','m=video']):
            return JSON({'type':'error'})
        try:
            reply=self.call(self.backend.answer(sdp),28)
            return JSON(dict(type='answer',sdp=reply))
        except Exception:
            return JSON({'type':'error'})

    def stats(self):
        async def snapshot():
            return self.backend.stats()
        return self.call(snapshot(),3) if self.thread.is_alive() else {}

    def close(self):
        if self.thread.is_alive():
            try:
                self.call(self.backend.close(),10)
            finally:
                self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join(timeout=3)


_WIDGET=r"""
const b=document.createElement('button'), s=document.createElement('p');
document.body.append(b,s);b.innerText='配对 Dive WebRTC';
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


def rtc_pair():
    display(Javascript(_WIDGET.replace('__RTC_CALLBACK__',_rtc_host.callback)))


def rtc_stats():
    """local_udp 是 Colab、remote_udp 是对端的 SDP 候选数，并非连通数量。只显示类型和计数。"""
    return _rtc_host.stats()


def rtc_close():
    _rtc_host.close()


_rtc_host=_RtcHost()
b=_rtc_host.backend
rtc_pair()
