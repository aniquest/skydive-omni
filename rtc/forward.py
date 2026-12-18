"""Constrained datagram transport. No media keys, codecs, or local inference."""
import base64
import collections
import ipaddress
import time
from colab_signaling import Cloud, valid_sdp
import asyncio
import json
import secrets
from aiohttp import web, WSMsgType

ORIGIN = 'http://127.0.0.1:42195'
PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Dive RTC Forward</title>
<style>body{font:16px system-ui;background:#f3f7ff;color:#192d59;max-width:30em;margin:8vh auto;padding:26px}
input,button{font:inherit;padding:10px;border:1px solid #cee0ff;border-radius:15px}
button{background:#105ce6;color:white}button:disabled{opacity:.55}p{line-height:1.55}</style>
<h2>Dive · 加密数据包转发</h2>
<p id="info">请从自己的 Colab 输出窗口打开本页。</p>
<input type="password" id="pin" placeholder="本机临时配对码" maxlength="16" autocomplete="off" spellcheck="false">
<button id="pair" disabled>连接</button>
<script>
let origin,ws,pending;
const info=document.querySelector('#info'), btn=document.querySelector('#pair'), input=document.querySelector('#pin');
const post=msg=>{if(!opener||opener.closed){ws?.close();return;}opener.postMessage(msg,origin)};
window.addEventListener('message', e=>{
 if(!opener || e.source!==opener || !/^https:\/\/(?:[a-z0-9.-]+-colab\.googleusercontent\.com|colab\.research\.google\.com)$/.test(e.origin))return;
 if(e.data==='DIVE-RTC-HELLO'){
   if(origin && origin!==e.origin)return;
   origin=e.origin;btn.disabled=false;
   info.innerText='已验证 Colab 页面。请确认该笔记本属于自己，再输入本机显示的配对码。';
   post('DIVE-RTC-PAIR');return;
 }
 if(e.origin!==origin || typeof e.data!=='string'||e.data.length>200000||ws?.readyState!==1||!pending)return;
 try{
   const m=JSON.parse(e.data);
   if(m.id!==pending)return;
   if(m.type==='packets'&&Array.isArray(m.packets)&&m.packets.length<=128){
     if(ws.bufferedAmount<400000)ws.send(JSON.stringify({type:'packets',id:pending,packets:m.packets}));
     return;
   }
   if(m.type==='answer' && typeof m.sdp==='string'&&m.sdp.length<=65536&&m.sdp.startsWith('v=0')){
     ws.send(JSON.stringify({type:'answer',id:pending,sdp:m.sdp}));
   }else if(m.type==='error'){ws.send(JSON.stringify({type:'error',id:pending}))}
   else return;
   if(m.type==='error')pending=null;
 }catch{}
});
btn.onclick=()=>{
 if(ws){ws.close();return;}
 if(!origin||!/^[a-f0-9]{16}$/.test(input.value)){info.innerText='请输入 16 位配对码';return;}
 let code=input.value;input.value='';
 ws=new WebSocket('ws://127.0.0.1:42195/dive');
 ws.onopen=()=>{ws.send(JSON.stringify({type:'pair',code}));code=''};
 ws.onmessage=e=>{
   try{
     const m=JSON.parse(e.data);
     if(m.type==='paired'){btn.innerText='断开';info.innerText='已配对。请保持此窗口打开，本机只转发加密媒体包和连接协商信息。';post('DIVE-RTC-READY');return;}
     if(m.type==='packets'&&pending&&m.id===pending&&Array.isArray(m.packets)&&m.packets.length<=128){
       post(JSON.stringify({type:'packets',id:pending,packets:m.packets}));return;
     }
     if(m.type==='offer'&&/^[a-f0-9]{24}$/.test(m.id)&&typeof m.sdp==='string'&&m.sdp.length<=65536){
       pending=m.id;post(JSON.stringify({type:'offer',id:m.id,sdp:m.sdp}));
     }
   }catch{}
 };
 ws.onclose=()=>{ws=null;pending=null;info.innerText='配对已断开，请核对配对码。';btn.innerText='连接';post('DIVE-RTC-CLOSED')};
};
input.onkeydown=e=>{if(e.key==='Enter'&&!btn.disabled&&!ws)btn.click()};
setInterval(()=>{if(ws&&(!opener||opener.closed))ws.close()},2000);
</script></html>"""


def _lan(ip):
    addr=ipaddress.IPv4Address(ip)
    if not any(addr in ipaddress.IPv4Network(cidr) for cidr in
               ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16','100.64.0.0/10')):
        raise ValueError('Expected a private LAN IPv4 address')
    return str(addr)


def _sections(sdp):
    if not valid_sdp(sdp):
        raise ValueError('Invalid offer/answer')
    sections=[[]]
    for line in sdp.splitlines():
        if line.startswith('m='):
            sections.append([])
        sections[-1].append(line)
    head,*media=sections
    bundle=next((s.split()[1:] for s in head if s.startswith('a=group:BUNDLE ')),[])
    mids=[]
    for part,kind in zip(media,('audio','video','application')):
        desc=part[0].split()
        profile='UDP/DTLS/SCTP' if kind=='application' else 'UDP/TLS/RTP/SAVPF'
        if len(desc)<4 or desc[0]!='m='+kind or desc[2]!=profile:
            raise ValueError('Encrypted BUNDLE required')
        if kind!='application' and 'a=rtcp-mux' not in part:
            raise ValueError('RTCP mux required')
        mids.append(next((s[6:] for s in part if s.startswith('a=mid:')),None))
        for field in ('a=fingerprint:sha-256 ','a=ice-ufrag:','a=ice-pwd:'):
            if not any(s.lower().startswith(field) and len(s)>len(field) for s in head+part):
                raise ValueError('Missing ICE or DTLS parameters')
    if len(set(mids))!=3 or mids!=bundle:
        raise ValueError('Only a single audio-first BUNDLE is supported')
    return sections


def phone_endpoint(offer, phone):
    phone=_lan(phone)
    audio=_sections(offer)[1]
    for line in audio:
        fields=line.split()
        if (line.startswith('a=candidate:') and len(fields)>=8 and fields[1]=='1'
                and fields[2].lower()=='udp' and fields[4]==phone and fields[6:8]==['typ','host']
                and fields[5].isdigit() and 1024<=int(fields[5])<=65535):
            return phone,int(fields[5])
    raise ValueError('Missing host candidate matching paired phone')


def relay_answer(sdp,host,port):
    host=_lan(host)
    if not 1024<=port<=65535:
        raise ValueError('Invalid port')
    head,*media=_sections(sdp)
    candidate=f'a=candidate:dive 1 UDP 16777215 {host} {port} typ relay raddr 0.0.0.0 rport 0'
    lines=[]
    for part in (head,*media):
        for line in part:
            if line.startswith(('a=candidate:', 'a=end-of-candidates','a=remote-candidates:')):
                continue
            if line.startswith('m='):
                fields=line.split()
                fields[1]=str(port)
                line=' '.join(fields)
            elif line.startswith('c='):
                line=f'c=IN IP4 {host}'
            elif line.startswith('a=rtcp:'):
                line=f'a=rtcp:{port} IN IP4 {host}'
            lines.append(line)
        if part is not head:
            lines.extend((candidate,'a=end-of-candidates'))
    return '\r\n'.join(lines)+'\r\n'


def packet_kind(data):
    size=len(data)
    if not 12<=size<=1500:
        return None
    if data[:2] in (b'\x00\x01',b'\x01\x01',b'\x01\x11',b'\x00\x11'):
        if (size>=20 and data[4:8]==b'\x21\x12\xa4\x42' and size%4==0
                and int.from_bytes(data[2:4],'big')==size-20):
            return 'stun'
    if data[0] in (20,21,22,23,24) or data[0]&0xe0==0x20:
        # A DTLS datagram can contain several records, including both
        # ChangeCipherSpec and Finished. Check record lengths without opening any.
        pos=0
        protected=False
        while pos<size:
            # RFC 9147 unified DTLS 1.3 record header. WebRTC endpoints
            # here do not negotiate a CID. Only look at framing, never keys.
            tag=data[pos]
            if tag&0xe0==0x20:
                if tag&0x10:
                    return None
                header=1+(2 if tag&8 else 1)+(2 if tag&4 else 0)
                if size-pos<header:
                    return None
                end=pos+header
                length=int.from_bytes(data[end-2:end],'big') if tag&4 else size-end
                if length<16 or end+length>size:
                    return None
                pos=end+length
                protected=True
                continue
            if (size-pos<13 or data[pos] not in (20,21,22,23,24)
                    or data[pos+1:pos+3] not in (b'\xfe\xff',b'\xfe\xfd')):
                return None
            length=int.from_bytes(data[pos+11:pos+13],'big')
            if data[pos+3:pos+5]!=b'\0\0' and length>=16:
                protected=True
            pos+=13+length
        if pos==size:
            return 'dtls-protected' if protected else 'dtls'
    if data[0]>>6==2:
        if 192<=data[1]<=223:
            return 'media' if size>=22 else None
        if size>=22+4*(data[0]&15):
            return 'media'
    return None


class Pipe(asyncio.DatagramProtocol):
    def __init__(self, peer, endpoint):
        self.peer=peer
        self.endpoint=endpoint
        self.id=secrets.token_hex(12)
        self.answer=asyncio.get_running_loop().create_future()
        self.udp=self.task=None
        self.deadline=time.monotonic()+180
        self.stun=set()
        self.dtls=set()
        self.counters=collections.Counter()
        self.budget={}
        self.queue=collections.deque(maxlen=80)

    async def open(self,host):
        # A connected UDP socket limits both directions to the one phone tuple.
        self.udp,_=await asyncio.get_running_loop().create_datagram_endpoint(
            lambda:self,local_addr=(host,0),remote_addr=self.endpoint)
        self.port=self.udp.get_extra_info('sockname')[1]
        self.task=asyncio.create_task(self.flush())

    def allowed(self,data,side):
        now=time.monotonic()
        if now>=self.deadline:
            return False
        sec,count,total=self.budget.get(side,(0,0,0))
        if sec!=int(now):
            sec,count,total=int(now),0,0
        if count>=600 or total+len(data)>600000:
            return False
        self.budget[side]=(sec,count+1,total+len(data))
        kind=packet_kind(data)
        self.counters[side+'_'+str(kind)]+=1
        if kind=='stun':
            self.stun.add(side)
            return True
        if kind in ('dtls','dtls-protected') and len(self.stun)==2:
            if kind=='dtls-protected':
                self.dtls.add(side)
            return True
        # SRTP has no plaintext/encrypted flag. Only permit its framing after
        # both endpoints sent a nonzero DTLS epoch on this secure profile.
        return kind=='media' and len(self.dtls)==2

    def datagram_received(self,data,addr):
        if addr==self.endpoint and self.allowed(data,'phone'):
            self.queue.append(base64.b64encode(data).decode('ascii'))

    def deliver(self,packets):
        if not self.udp or not isinstance(packets,list) or len(packets)>128:
            return
        for value in packets:
            if not isinstance(value,str) or len(value)>2000:
                continue
            try:
                data=base64.b64decode(value,validate=True)
            except ValueError:
                continue
            if self.allowed(data,'cloud') and self.udp:
                self.udp.sendto(data)

    async def flush(self):
        try:
            while time.monotonic()<self.deadline and not self.peer.closed:
                await asyncio.sleep(.04)
                sec=int(time.monotonic())
                if self.counters and sec%5==0 and getattr(self,'last_log',-1)!=sec:
                    self.last_log=sec
                    print('FORWARD',dict(self.counters),flush=True)
                if self.queue:
                    batch=list(self.queue)
                    self.queue.clear()
                    await asyncio.wait_for(self.peer.send_json(
                        dict(type='packets',id=self.id,packets=batch)),2)
        except (TimeoutError,ConnectionError,RuntimeError):
            pass
        finally:
            self.close()

    def close(self):
        if self.task and self.task is not asyncio.current_task():
            self.task.cancel()
        if self.udp:
            self.udp.close()
            self.udp=None
        self.queue.clear()
        if not self.answer.done():
            self.answer.set_exception(ConnectionError('Forwarding stopped'))
            self.answer.exception()


class Forward(Cloud):
    def __init__(self,host,phone):
        super().__init__()
        self.host,self.phone=_lan(host),_lan(phone)
        if self.host==self.phone:
            raise ValueError('Expected a separate phone address')
        self.pipe=None

    async def start(self):
        app=web.Application(client_max_size=200000)
        app.router.add_get('/',self._page)
        app.router.add_get('/dive',self._connect)
        self.runner=web.AppRunner(app,access_log=None,shutdown_timeout=1)
        await self.runner.setup()
        await web.TCPSite(self.runner,'127.0.0.1',42195).start()
        print('Temporary RTC forwarding pairing code:',self.code,flush=True)

    async def _page(self,request):
        if request.host!='127.0.0.1:42195':
            raise web.HTTPForbidden()
        return web.Response(text=PAGE,content_type='text/html',headers={
            'Cache-Control':'no-store','Referrer-Policy':'no-referrer',
            'Content-Security-Policy':"default-src 'none'; style-src 'unsafe-inline'; "
             "script-src 'unsafe-inline'; connect-src ws://127.0.0.1:42195; frame-ancestors 'none'"})

    async def _connect(self,request):
        if request.host!='127.0.0.1:42195' or request.headers.get('Origin')!=ORIGIN:
            raise web.HTTPForbidden()
        ws=web.WebSocketResponse(max_msg_size=200000,compress=False,heartbeat=30)
        await ws.prepare(request)
        try:
            auth=await asyncio.wait_for(ws.receive_json(),5)
            if (self.peer is not None or not isinstance(auth,dict) or set(auth)!={'type','code'}
                    or auth['type']!='pair' or not isinstance(auth['code'],str)
                    or not secrets.compare_digest(self.code,auth['code'])):
                await ws.close(code=1008)
                return ws
            self.peer=ws
            await ws.send_json({'type':'paired'})
            self.ready.set()
            print('RTC forwarding linked',flush=True)
            async for raw in ws:
                if raw.type!=WSMsgType.TEXT:
                    break
                msg=json.loads(raw.data)
                p=self.pipe
                if not p or not isinstance(msg,dict) or msg.get('id')!=p.id:
                    continue
                if msg.get('type')=='packets' and set(msg)=={'type','id','packets'}:
                    p.deliver(msg['packets'])
                elif not p.answer.done():
                    if (msg.get('type')=='answer' and set(msg)=={'type','id','sdp'}
                            and valid_sdp(msg['sdp'])):
                        p.answer.set_result(msg['sdp'])
                    else:
                        p.answer.set_exception(ValueError('SDP negotiation failed'))
        except (TimeoutError,ConnectionError,ValueError,TypeError,RecursionError):
            pass
        finally:
            if self.peer is ws:
                self.ready.clear()
                self.peer=None
                if self.pipe:
                    self.pipe.close()
                    self.pipe=None
            await ws.close()
        return ws

    async def answer(self,offer_sdp):
        endpoint=phone_endpoint(offer_sdp,self.phone)
        async with self.lock:
            if not self.ready.is_set() or self.peer is None or self.peer.closed:
                raise ConnectionError('Pair Colab first')
            if self.pipe:
                self.pipe.close()
            p=self.pipe=Pipe(self.peer,endpoint)
            try:
                await p.open(self.host)
                await self.peer.send_json(dict(type='offer',id=p.id,sdp=offer_sdp))
                answer=await asyncio.wait_for(p.answer,35)
                return relay_answer(answer,self.host,p.port)
            except BaseException:
                p.close()
                raise

    async def close(self):
        if self.pipe:
            self.pipe.close()
            self.pipe=None
        await super().close()
