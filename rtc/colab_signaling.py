"""Pair one Colab output with this machine. Only SDP crosses the popup and socket."""
import asyncio
import json
import secrets
from aiohttp import web, WSMsgType

ORIGIN = 'http://127.0.0.1:42194'
PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Dive RTC</title>
<style>body{font:16px system-ui;background:#f3f7ff;color:#192d59;max-width:30em;margin:8vh auto;padding:26px}
input,button{font:inherit;padding:10px;border:1px solid #cee0ff;border-radius:15px}
button{background:#105ce6;color:white}button:disabled{opacity:.55}p{line-height:1.55}</style>
<h2>Dive · WebRTC</h2>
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
 if(e.origin!==origin || typeof e.data!=='string'||e.data.length>131072||ws?.readyState!==1||!pending)return;
 try{
   const m=JSON.parse(e.data);
   if(m.id!==pending)return;
   if(m.type==='answer' && typeof m.sdp==='string'&&m.sdp.length<=65536&&m.sdp.startsWith('v=0')){
     ws.send(JSON.stringify({type:'answer',id:pending,sdp:m.sdp}));
   }else if(m.type==='error'){ws.send(JSON.stringify({type:'error',id:pending}))}
   else return;
   pending=null;
 }catch{}
});
btn.onclick=()=>{
 if(ws){ws.close();return;}
 if(!origin||!/^[a-f0-9]{16}$/.test(input.value)){info.innerText='请输入 16 位配对码';return;}
 let code=input.value;input.value='';
 ws=new WebSocket('ws://127.0.0.1:42194/dive');
 ws.onopen=()=>{ws.send(JSON.stringify({type:'pair',code}));code=''};
 ws.onmessage=e=>{
   try{
     const m=JSON.parse(e.data);
     if(m.type==='paired'){btn.innerText='断开';info.innerText='已配对。请保持此窗口打开，音画直接通过 WebRTC 传输。';post('DIVE-RTC-READY');return;}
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


def valid_sdp(value):
    if not isinstance(value, str) or not 0 < len(value) <= 65536 or '\x00' in value:
        return False
    lines = value.splitlines()
    return (lines[0] == 'v=0' and all(len(line) >= 2 and line[1] == '=' for line in lines)
            and sorted(line.split(' ',1)[0] for line in lines if line.startswith('m=')) ==
            ['m=application','m=audio','m=video'])


class Cloud:
    def __init__(self, *, udp_forward=False):
        self.port = 42197 if udp_forward else 42194
        self.host = '127.0.0.1:' + str(self.port)
        self.page = PAGE
        if udp_forward:
            self.page = (PAGE.replace('42194', '42197')
                         .replace('Dive · WebRTC', 'Dive · 加密 UDP 转发')
                         .replace('音画直接通过 WebRTC 传输。', 'Mac 将转发加密的 WebRTC 包，浏览器只交换信令。'))
        self.code = secrets.token_hex(8)
        self.ready = asyncio.Event()
        self.peer = self.runner = self.pending = None
        self.lock = asyncio.Lock()

    async def start(self):
        app = web.Application(client_max_size=131072)
        app.router.add_get('/', self._page)
        app.router.add_get('/dive', self._connect)
        self.runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
        await self.runner.setup()
        await web.TCPSite(self.runner, '127.0.0.1', self.port).start()
        print('Temporary RTC pairing code:',self.code,flush=True)

    async def _page(self, request):
        if request.host != self.host:
            raise web.HTTPForbidden()
        return web.Response(text=self.page, content_type='text/html', headers={
            'Cache-Control':'no-store','Referrer-Policy':'no-referrer',
            'Content-Security-Policy':"default-src 'none'; style-src 'unsafe-inline'; "
             f"script-src 'unsafe-inline'; connect-src ws://{self.host}; frame-ancestors 'none'"})

    async def _connect(self, request):
        if request.host != self.host or request.headers.get('Origin') != 'http://' + self.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=131072, compress=False, heartbeat=30)
        await ws.prepare(request)
        try:
            auth = await asyncio.wait_for(ws.receive_json(),5)
            if (self.peer or not isinstance(auth,dict) or set(auth)!={'type','code'}
                    or auth['type']!='pair' or not isinstance(auth['code'],str)
                    or not secrets.compare_digest(self.code,auth['code'])):
                await ws.close(code=1008)
                return ws
            self.peer = ws
            await ws.send_json({'type':'paired'})
            self.ready.set()
            print('RTC signaling linked',flush=True)
            async for raw in ws:
                if raw.type != WSMsgType.TEXT:
                    break
                msg = json.loads(raw.data)
                if not self.pending or not isinstance(msg,dict):
                    continue
                key, future = self.pending
                if future.done() or msg.get('id') != key:
                    continue
                if (set(msg)=={'id','type','sdp'} and msg['type']=='answer'
                        and valid_sdp(msg['sdp'])):
                    future.set_result(msg['sdp'])
                else:
                    future.set_exception(ValueError('Colab SDP 协商失败'))
        except (asyncio.TimeoutError, ConnectionError, ValueError, TypeError, RecursionError):
            pass
        finally:
            if self.peer is ws:
                self.ready.clear()
                self.peer = None
                if self.pending and not self.pending[1].done():
                    self.pending[1].set_exception(ConnectionError('Colab 配对已断开'))
            await ws.close()
        return ws

    async def answer(self, offer_sdp: str) -> str:
        if not valid_sdp(offer_sdp):
            raise ValueError('需要音频、视频和数据通道的完整 SDP')
        async with self.lock:
            if not self.ready.is_set() or self.peer is None or self.peer.closed:
                raise ConnectionError('请先在 Colab 中配对')
            key = secrets.token_hex(12)
            future = asyncio.get_running_loop().create_future()
            self.pending = key, future
            try:
                await self.peer.send_json(dict(type='offer', id=key, sdp=offer_sdp))
                return await asyncio.wait_for(future,35)
            finally:
                self.pending = None
                future.cancel()

    async def close(self):
        self.ready.clear()
        if self.peer is not None:
            await self.peer.close()
        if self.runner:
            await self.runner.cleanup()
            self.runner = None
