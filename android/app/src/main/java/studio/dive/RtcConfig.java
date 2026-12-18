package studio.dive;

import javax.net.ssl.*;
import java.net.*;
import java.io.*;
import java.security.*;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import android.util.Log;

/** Pin is delivered out of band along with a short-lived, scoped signaling secret. */
final class RtcConfig {
    private static final long LEGACY_MS=30*60_000L, MAX_MS=2*60*60_000L;
    private final String pin, token;
    final String host,kind;
    final int port;
    final long expiresAt;
    private final long issuedAt, deadlineNanos;
    static volatile RtcConfig active;
    RtcConfig(String value) {
        if(value==null||value.length()>192)throw new IllegalArgumentException();
        String[] p=value.trim().split(":",-1);
        if(p.length>=5&&"l".equals(p[4]))throw new IllegalArgumentException("已停用本机推理，请使用云端或仅传输测试配对串");
        if((p.length!=5&&p.length!=6) || !p[0].matches("[0-9]{1,3}(\\.[0-9]{1,3}){3}") ||
            !p[1].matches("[0-9]{2,5}") || !p[2].matches("[a-f0-9]{64}") ||
            !p[3].matches("[a-f0-9]{32}") || !p[4].matches("[cdft]"))throw new IllegalArgumentException();
        for(String part:p[0].split("\\."))if(Integer.parseInt(part)>255)throw new IllegalArgumentException();
        host=p[0];port=Integer.parseInt(p[1]);pin=p[2];token=p[3];kind=p[4];
        if(port>65535||port<1)throw new IllegalArgumentException();
        issuedAt=System.currentTimeMillis();
        long end=issuedAt+LEGACY_MS;
        if(p.length==6){
            if(!p[5].matches("[0-9]{10}([0-9]{3})?"))throw new IllegalArgumentException();
            end=Long.parseLong(p[5])*(p[5].length()==10?1000L:1L);
        }
        if(end<=issuedAt)throw new IllegalArgumentException("配对已过期，请重新配对");
        expiresAt=Math.min(end,issuedAt+MAX_MS);
        deadlineNanos=System.nanoTime()+(expiresAt-issuedAt)*1_000_000L;
    }
    boolean expired(){
        long now=System.currentTimeMillis();
        return now>=expiresAt||now<issuedAt-1000L||System.nanoTime()-deadlineNanos>=0;
    }
    boolean samePairing(RtcConfig c){
        return c!=null&&port==c.port&&host.equals(c.host)&&kind.equals(c.kind)
                &&pin.equals(c.pin)&&token.equals(c.token);
    }
    // Persist the resolved deadline even for legacy codes, so restoring cannot renew them.
    byte[] vaultBytes(){
        return (host+":"+port+":"+pin+":"+token+":"+kind+":"+expiresAt)
                .getBytes(StandardCharsets.US_ASCII);
    }
    boolean forwarded(){return "f".equals(kind);}
    boolean directGpu(){return "d".equals(kind);}
    boolean canShare(){return directGpu()||forwarded()||"c".equals(kind);}
    String label(){return directGpu()?"云 GPU · 直连":forwarded()?"Colab · 加密转发":canShare()?"Colab · 直连":"仅测试传输";}

    static final class RouteError extends IOException {
        RouteError(String reason){super(reason);}
    }

    // Parse each candidate's actual type, including mixed-case or tab-separated SDP.
    // The WebRTC stack verifies the DTLS certificate against this fingerprint at handshake.
    void validateAnswer(String sdp) throws RouteError {
        if(sdp==null||!sdp.matches("(?s)v=0\\r?\\n.*")||sdp.indexOf('\0')>=0)
            throw new RouteError("后端未返回有效的 WebRTC 应答");
        boolean relay=false,sessionHash=false,media=false,mediaHash=false;
        String expectedHash=null;
        for(String raw:sdp.split("[\\r\\n]+")){
            String line=raw.trim().toLowerCase(Locale.ROOT);
            if(line.startsWith("a=candidate:")){
                String[] f=line.substring(12).trim().split("\\s+");
                if(f.length<8||!"typ".equals(f[6])||!f[7].matches("host|srflx|prflx|relay")
                        ||!f[5].matches("[0-9]{1,5}")||Integer.parseInt(f[5])<1||Integer.parseInt(f[5])>65535)
                    throw new RouteError("连接候选格式无效，请重新配对");
                for(int i=8;i<f.length;i++)if("typ".equals(f[i]))
                    throw new RouteError("连接候选类型存在冲突");
                boolean relayed="relay".equals(f[7]);
                if(forwarded()!=relayed)throw new RouteError(forwarded()
                    ?"加密转发模式只接受中继候选，已拒绝混合路径"
                    :"当前模式不接受中继候选，请检查配对方式");
                if(relayed&&(!host.equals(f[4])||!"udp".equals(f[2])||!"1".equals(f[1])))
                    throw new RouteError("中继地址与已配对的 Mac 不一致");
                relay|=relayed;
            }else if(forwarded()&&line.startsWith("m=")){
                if(media&&!mediaHash)throw new RouteError("媒体通道缺少 DTLS 指纹");
                media=true;
                mediaHash=sessionHash;
            }else if(forwarded()&&line.startsWith("a=fingerprint:")){
                String[] f=line.substring(14).trim().split("\\s+");
                int size=f[0].equals("sha-256")?32:f[0].equals("sha-384")?48:f[0].equals("sha-512")?64:0;
                if(size==0||f.length!=2||!f[1].matches("[0-9a-f]{2}(:[0-9a-f]{2}){"+(size-1)+"}"))
                    throw new RouteError("DTLS 证书指纹格式无效");
                if(size==32){
                    if(expectedHash!=null&&!expectedHash.equals(f[1]))
                        throw new RouteError("媒体通道 DTLS 指纹不一致");
                    expectedHash=f[1];
                    if(media)mediaHash=true;else sessionHash=true;
                }
            }
        }
        if(forwarded()&&!relay)throw new RouteError("未收到中继候选，请检查 Mac 加密转发服务");
        if(forwarded()&&(!media||!mediaHash))throw new RouteError("加密转发缺少有效的 SHA-256 证书指纹");
    }
    private byte[] decode(String hex){
        byte[] bytes=new byte[hex.length()/2];
        for(int i=0;i<bytes.length;i++)bytes[i]=(byte) Integer.parseInt(hex.substring(2*i,2*i+2),16);
        return bytes;
    }
    String exchange(String offer) throws Exception {
        if(expired())throw new RouteError("配对已过期，请重新配对");
        SSLContext tls=SSLContext.getInstance("TLS");
        tls.init(null,new TrustManager[]{new X509TrustManager(){
            public X509Certificate[] getAcceptedIssuers(){return new X509Certificate[0];}
            public void checkClientTrusted(X509Certificate[] c,String a)throws CertificateException{throw new CertificateException();}
            public void checkServerTrusted(X509Certificate[] c,String a)throws CertificateException{
                if(c==null||c.length==0)throw new CertificateException();
                try{
                    c[0].checkValidity();
                    if(!MessageDigest.isEqual(decode(pin),MessageDigest.getInstance("SHA-256").digest(c[0].getEncoded())))
                        throw new CertificateException("server changed");
                }catch(GeneralSecurityException e){throw new CertificateException(e);}
            }
        }},new SecureRandom());
        HttpsURLConnection conn=(HttpsURLConnection)new URL("https",host,port,"/v1/offer").openConnection(Proxy.NO_PROXY);
        try {
            conn.setSSLSocketFactory(tls.getSocketFactory());
            conn.setInstanceFollowRedirects(false);conn.setUseCaches(false);
            conn.setConnectTimeout(8000);conn.setReadTimeout(38000);
            conn.setRequestProperty("Authorization","Bearer "+token);
            conn.setRequestProperty("Content-Type","application/sdp");
            conn.setRequestMethod("POST");conn.setDoOutput(true);
            byte[] body=offer.getBytes(StandardCharsets.US_ASCII);
            conn.setFixedLengthStreamingMode(body.length);
            try(OutputStream out=conn.getOutputStream()){out.write(body);}
            int status=conn.getResponseCode();
            if(status!=200){Log.i("DiveRTC","signaling status="+status);throw new IOException();}
            ByteArrayOutputStream bytes=new ByteArrayOutputStream();
            try(InputStream in=conn.getInputStream()){
                byte[] buf=new byte[4096];int n;
                while((n=in.read(buf))>0){if(bytes.size()+n>96000)throw new IOException();bytes.write(buf,0,n);}
            }
            String result=bytes.toString("US-ASCII");
            if(expired())throw new RouteError("配对已过期，请重新配对");
            validateAnswer(result);
            return result;
        }finally{conn.disconnect();}
    }
}
