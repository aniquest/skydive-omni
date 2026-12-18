"""One-phone experimental WebRTC endpoint. Only authenticated offer/answer goes over HTTPS."""
import argparse, asyncio, contextlib, datetime, ipaddress, json, os, pathlib
import secrets, signal, ssl, tempfile, time
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

def identity(host):
    key=ec.generate_private_key(ec.SECP256R1())
    subject=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,host)])
    now=datetime.datetime.now(datetime.timezone.utc)
    cert=(x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now-datetime.timedelta(minutes=20)).not_valid_after(now+datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(host))]),critical=False)
        .sign(key,hashes.SHA256()))
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version=ssl.TLSVersion.TLSv1_2
    with tempfile.TemporaryDirectory() as d:
        pem=pathlib.Path(d)/'identity.pem'
        pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM)+key.private_bytes(
            serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        ctx.load_cert_chain(pem)
    return ctx,cert.fingerprint(hashes.SHA256()).hex()

def candidates(s):
    return {n:s.count(' typ '+n) for n in ['host','srflx','relay']}

async def main(args):
    if args.cloud == args.test_link:
        raise ValueError('Choose exactly one of --cloud and --test-link.')
    if args.forward and (not args.cloud or not args.phone):
        raise ValueError('--forward requires --cloud and --phone.')
    host=str(ipaddress.IPv4Address(args.host))
    if host=='0.0.0.0':raise ValueError('Please choose one interface.')
    if args.forward:
        from forward import Forward
        service=Forward(host,args.phone)
        kind='f'
    elif args.cloud:
        from colab_signaling import Cloud
        service=Cloud()
        kind='c'
    else:
        from backend import Backend
        service=Backend(None,step=args.step,stun=args.stun)
        kind='t'
    await serve(args,service,kind)


async def serve(args,service,kind):
    """Serve one pinned HTTPS signaling endpoint for the selected transport."""
    host=str(ipaddress.IPv4Address(args.host))
    ctx,pin=identity(host)
    key=secrets.token_hex(16)
    gate=asyncio.Lock()
    async def exchange(request):
        if args.phone and request.remote!=args.phone:raise web.HTTPForbidden()
        if not secrets.compare_digest(request.headers.get('Authorization','').encode(),('Bearer '+key).encode()):
            raise web.HTTPForbidden()
        if gate.locked():raise web.HTTPConflict()
        try:
            offer=(await request.read()).decode('ascii')
            if not (offer.startswith('v=0') and 'm=video' in offer and 'm=audio' in offer and 'm=application' in offer):
                raise web.HTTPBadRequest()
            print('OFFER',candidates(offer),flush=True)
            async with gate:
                answer=await asyncio.wait_for(service.answer(offer),36)
            if not isinstance(answer,str) or not answer.startswith('v=0'):raise ValueError()
            print('ANSWER',candidates(answer),flush=True)
            return web.Response(text=answer,headers={'Cache-Control':'no-store'},content_type='application/sdp')
        except web.HTTPException:raise
        except Exception as e:
            print('Negotiation error',type(e).__name__,flush=True)
            raise web.HTTPServiceUnavailable()
    app=web.Application(client_max_size=96000)
    app.router.add_post('/v1/offer',exchange)
    runner=web.AppRunner(app,access_log=None)
    temp=None
    try:
        await service.start()
        await runner.setup()
        await web.TCPSite(runner,host,args.port,ssl_context=ctx).start()
        code=f'{host}:{args.port}:{pin}:{key}:{kind}:{int(time.time()+args.minutes*60)}'
        if args.pair_file:
            path=pathlib.Path(args.pair_file)
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'w') as f:
                temp=(path,os.fstat(f.fileno()))
                f.write(code)
        else:print('Dive pairing code:',code,flush=True)
        print('READY |',kind,'|',args.minutes,'minutes | control only on HTTPS',flush=True)
        stop=asyncio.Event()
        for sig in (signal.SIGINT,signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):asyncio.get_running_loop().add_signal_handler(sig,stop.set)
        until=time.monotonic()+args.minutes*60
        previous=None
        while time.monotonic()<until and not stop.is_set():
            with contextlib.suppress(TimeoutError):await asyncio.wait_for(stop.wait(),2)
            if kind in ('t','d'):
                row=service.stats()
                if row and row!=previous:
                    print('MEASURE',json.dumps(row,sort_keys=True),flush=True)
                    previous=row
    finally:
        try:
            if temp is not None:
                path,created=temp
                with contextlib.suppress(FileNotFoundError):
                    if os.path.samestat(path.lstat(),created):
                        path.unlink()
        finally:
            await runner.cleanup()
            await service.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--host',required=True,help='local IPv4 of this host, reachable by phone')
    ap.add_argument('--phone',help='restrict signaling to a particular client IPv4')
    ap.add_argument('--forward',action='store_true',help='forward encrypted WebRTC datagrams for --cloud --phone only')
    ap.add_argument('--port',type=int,default=42204)
    ap.add_argument('--pair-file',help='exclusive, temporary pairing file for device provisioning')
    ap.add_argument('--minutes',type=int,default=30)
    ap.add_argument('--step',type=int,choices=[400,500,1000],default=400,help='--test-link audio chunk duration in ms')
    ap.add_argument('--stun',default=None,help='--test-link STUN server')
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--cloud',action='store_true',help='offer/answer only to your own interactive Colab session')
    group.add_argument('--test-link',action='store_true',help='WAIT-only media test without inference')
    args=ap.parse_args()
    if args.forward and (not args.cloud or not args.phone):
        ap.error('--forward requires --cloud and --phone')
    asyncio.run(main(args))
