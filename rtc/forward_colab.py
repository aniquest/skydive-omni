"""Optional, explicit WebRTC packet forwarding for this Colab session.
The session is still terminated by aiortc, on the L4 VM. No general network destination.
"""
import asyncio, base64, collections, json, re, secrets, time
from aioice.ice import get_host_addresses
from google.colab import output
from IPython.display import JSON, Javascript, display

def _forward_sdp(offer, addr):
    lines=offer.splitlines()
    if not (len(offer)<65536 and lines[0]=='v=0'
            and all(len(l)>=2 and l[1]=='=' for l in lines)
            and any(l.startswith('a=group:BUNDLE ') for l in lines)
            and any(l.startswith('a=fingerprint:sha-256 ') for l in lines)
            and [l.split(' ',1)[0] for l in lines if l.startswith('m=')]==['m=audio','m=video','m=application']):
        raise ValueError('unsupported SDP')
    result=[]
    audio=False
    def finish():
        if audio:
            result.append('a=candidate:325 1 udp 16777215 %s %d typ relay raddr 0.0.0.0 rport 0'%addr)
        result.append('a=end-of-candidates')
    media=False
    for l in lines:
        if l.startswith('m='):
            if media:finish()
            media=True
            audio=l.startswith('m=audio ')
        if not l.startswith(('a=candidate:','a=end-of-candidates','a=remote-candidates:')):
            result.append(l)
    finish()
    return '\r\n'.join(result)+'\r\n'

def _packet(p):
    return (12<=len(p)<=1500 and (128<=p[0]<192 or 20<=p[0]<=63
             or (p[0]<=3 and p[4:8]==b'\x21\x12\xa4\x42')))

class _Box(asyncio.DatagramProtocol):
    def __init__(self):
        self.pending=collections.deque(maxlen=180)
        self.endpoint=None
        self.tx=self.rx=self.rounds=0
    def datagram_received(self,p,addr):
        if self.endpoint==addr and _packet(p):
            self.pending.append(base64.b64encode(p).decode())
            self.rx+=1

class _ForwardExperiment:
    def __init__(self,host):
        self.host=host
        self.transport=self.box=self.tag=None
        self.deadline=0
        self.callback='dive.rtc_fwd_'+secrets.token_hex(10)
        output.register_callback(self.callback,self.dispatch)
    def close(self):
        self.tag=None
        if self.transport:
            self.transport.close()
            self.transport=None
    async def begin(self,tag,offer):
        self.close()
        network=get_host_addresses(use_ipv4=True,use_ipv6=False)[0]
        transport,box=await asyncio.get_running_loop().create_datagram_endpoint(_Box,local_addr=(network,0))
        try:
            offer=_forward_sdp(offer,transport.get_extra_info('sockname')[:2])
            b=self.host.backend
            answer=await b.answer(offer,use_stun=False)
            # Bind ONLY to the local audio/BUNDLE socket allocated by this aiortc peer.
            peer=b.session.pc
            transport_ice=peer.getTransceivers()[0].receiver.transport.transport
            options=transport_ice.iceGatherer.getLocalCandidates()
            target=next(c for c in options if c.type=='host' and c.ip==network and c.protocol=='udp')
            box.endpoint=(network,target.port)
            self.transport,self.box,self.tag=transport,box,tag
            self.deadline=time.monotonic()+172
            asyncio.get_running_loop().call_later(173,transport.close)
            return dict(type='answer',id=tag,sdp=answer)
        except BaseException:
            transport.close()
            raise
    async def burst(self,tag,packets):
        if self.tag!=tag or not self.transport or time.monotonic()>=self.deadline:
            return dict(type='closed',id=tag)
        b=self.box
        b.rounds+=1
        for encoded in packets:
            if not isinstance(encoded,str) or len(encoded)>2000:continue
            p=base64.b64decode(encoded,validate=True)
            if _packet(p):
                self.transport.sendto(p,b.endpoint)
                b.tx+=1
        return dict(type='packets',id=tag,packets=[b.pending.popleft() for _ in range(min(len(b.pending),80))])
    def dispatch(self,m):
        try:
            tag=m['id']
            if not re.fullmatch('[a-f0-9]{24}',tag):raise ValueError()
            if m['type']=='offer':
                return JSON(self.host.call(self.begin(tag,m['sdp']),22))
            if m['type']=='packets' and isinstance(m['packets'],list) and len(m['packets'])<=100:
                return JSON(self.host.call(self.burst(tag,m['packets']),3))
        except Exception as e:
            self.last_error=type(e).__name__
        return JSON(dict(type='error'))
    def stats(self):
        b=self.box
        s=self.host.backend.session
        return dict(to_rtc=b.tx if b else 0,from_rtc=b.rx if b else 0,batches=b.rounds if b else 0,
                    error=getattr(self,'last_error',''),ice=s.pc.iceConnectionState if s else '-',
                    state=s.pc.connectionState if s else '-', **self.host.stats())

_FORWARD_WIDGET=r"""
const host='http://127.0.0.1:42195';
const b=document.createElement('button'),info=document.createElement('p');
b.textContent='配对 Dive 加密转发';b.style.cssText='padding:10px 18px;background:#136c60;color:white;border:0;border-radius:20px';
document.body.append(b,info);
let w, hello, sess;
b.onclick=()=>{
 if(w&&!w.closed){w.focus();return}
 w=window.open(host+'/','_blank','popup,width=510,height=420');let n=0;
 clearInterval(hello);hello=setInterval(()=>{
   if(!w||w.closed||n++>48){clearInterval(hello);return}
   w.postMessage('DIVE-RTC-HELLO',host)
 },250)
};
const send=m=>w.postMessage(JSON.stringify(m),host);
const ask=async m=>(await google.colab.kernel.invokeFunction('__CALL__',[m],{})).data['application/json'];
function stop(){if(sess)clearInterval(sess.timer);sess=null}
window.addEventListener('message',async e=>{
 if(e.origin!==host||e.source!==w||typeof e.data!=='string'||e.data.length>200000)return;
 if(e.data==='DIVE-RTC-PAIR'){clearInterval(hello);info.textContent='请在本机窗口完成配对';return}
 if(e.data==='DIVE-RTC-READY'){info.textContent='已配对，等待小米';return}
 if(e.data==='DIVE-RTC-CLOSED'){stop();info.textContent='已断开';return}
 let m;try{m=JSON.parse(e.data)}catch{return}
 if(!/^[a-f0-9]{24}$/.test(m.id))return;
 if(m.type==='packets'&&sess?.id===m.id&&Array.isArray(m.packets)){
   sess.queue.push(...m.packets);if(sess.queue.length>220)sess.queue.splice(0,sess.queue.length-220);
   // Flush from the packet event, even when the browser coalesces timers.
   if(sess.flush && Date.now()-sess.sent>=32)void sess.flush();
   return
 }
 if(m.type!=='offer'||typeof m.sdp!=='string'||m.sdp.length>65536)return;
 stop();
 const s=sess={id:m.id,queue:[],inflight:0,rounds:0,tx:0,rx:0,start:Date.now(),seen:Date.now()};
 try{
   const r=await ask(m);if(s!==sess)return;
   if(!r||r.type!=='answer')throw Error();
   send(r);info.textContent='连接信息已交换，等待加密数据包';
   s.sent=0;
   s.flush=async()=>{
     if(s!==sess)return;
     if(w.closed||Date.now()-s.start>171000||Date.now()-s.seen>18000){stop();return}
     if(s.inflight>=7)return;
     const pk=s.queue.splice(0,80);
     if(pk.length)s.seen=Date.now();
     if(!pk.length&&(s.inflight>=2||Date.now()-s.sent<100))return;
     if(pk.length)s.sent=Date.now();
     s.inflight++;s.tx+=pk.length;
     try{
       const reply=await ask({type:'packets',id:m.id,packets:pk});
       if(s!==sess)return;
       if(reply?.type==='closed'){stop();return}
       if(reply?.type!=='packets')throw Error();
       if(reply.packets.length){send(reply);s.rx+=reply.packets.length}
       if(++s.rounds%10===0)info.textContent='加密转发 · 收到 '+s.tx+' 包，返回 '+s.rx+' 包';
     }catch{info.textContent='加密包交换中断'}finally{s.inflight--}
   };
   s.timer=setInterval(s.flush,54);
   void s.flush()
 }catch{send({type:'error',id:m.id});info.textContent='转发协商失败'}
});
google.colab.output.setIframeHeight(112,true)
"""
def forward_pair():
    display(Javascript(_FORWARD_WIDGET.replace('__CALL__',_rtc_forward.callback)))
def forward_stats():
    return _rtc_forward.stats()

if globals().get('_rtc_forward') and _rtc_forward.host.thread.is_alive():
    _rtc_forward.host.loop.call_soon_threadsafe(_rtc_forward.close)
_rtc_forward=_ForwardExperiment(_rtc_host)
forward_pair()
