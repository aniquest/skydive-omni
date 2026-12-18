package studio.dive;

import android.content.*;
import android.graphics.Bitmap;
import android.os.*;
import android.util.Log;
import org.json.*;

final class RtcSession {
    interface Listener {
        void status(String info);
        void ready(int step);
        void action(int seq, int rev, String action, long age, int compute, int video, int audio);
        void error(String message);
    }
    private final Handler main=new Handler(Looper.getMainLooper());
    private final Context app;
    private RtcStandby transport;
    private RtcPeer peer;
    private Intent projection;
    private int width, height;
    private boolean microphone, textMode;
    private int instructionId;
    private long issuedAt;
    private final RtcConfig config;
    private final Listener owner;
    private boolean closed, ready, open, staleBeforeDispatch;
    private int revision=1,lastSeq,pendingSeq,pendingRev;
    private String mode;
    private long started, lastReply;
    int queueMs, responses;
    String phase="",caption="";
    private static final String TAG="DiveRTC";
    static final long MAX_AGE_MS=2200;
    RtcSession(Context context, RtcConfig config,Listener l) {
        app=context.getApplicationContext();this.config=config;owner=l;
    }
    void start(String mode,boolean mic,Intent projection,int width,int height){
        if(this.mode!=null||closed||!mode.matches("board|screen|target"))throw new IllegalStateException();
        if("target".equals(mode) && (mic || projection!=null || !(owner instanceof TargetActivity))){
            error("随机方块测试仅支持静音画板");return;
        }
        if(config==null||config.expired()){error("配对已过期，请重新配对");return;}
        if((projection!=null || owner instanceof RtcLauncher) != "screen".equals(mode) || (projection!=null && owner instanceof RtcLauncher)||width<=0||height<=0){
            error("请重新选择要共享的窗口");return;
        }
        if(!config.canShare()&&(!"board".equals(mode)||projection!=null)){
            error("仅传输测试只支持红蓝测试板");return;
        }
        if("t".equals(config.kind)&&mic){error("仅传输测试只允许样例音频");return;}
        textMode="screen".equals(mode)&&projection!=null;
        this.mode=mode;started=now();microphone=mic;
        this.projection=projection==null?null:new Intent(projection);
        this.width=width;this.height=height;
        transport=RtcStandby.claim(app,config,this);
        if(transport==null){error("另一会话正在使用连接");return;}
        main.postDelayed(()->{if(!ready)error("建立连接超时，请检查网络与推理端");},90000);
        transport.activate();
    }
    private static long now(){return SystemClock.elapsedRealtime();}
    void revision(int rev){revision=rev;if(ready&&!closed)tick();}
    void frame(Bitmap b){if(ready&&!closed)peer.frame(b,System.nanoTime());}
    void pcm(byte[] b){if(ready&&!closed)peer.pcm(b);}
    void status(String info){if(!closed)owner.status(info);}
    void open(RtcPeer connected){
        if(closed||open)return;
        if(config.expired()){error("配对已过期，请重新配对");return;}
        peer=connected;
        open=true;
        status(config.label()+" · 已连接 · 正在初始化");
        String tag="target".equals(mode)?",\"frame_tag\":\"rev16\"":"";
        if(textMode)tag=",\"input\":\"text\"";
        if(!closed&&!peer.send("{\"type\":\"start\",\"mode\":\""+mode+"\""+tag+"}"))error("无法启动数据通道");
    }
    // Actions are dispatched synchronously on main. A rejected action must also
    // release the backend's pending slot, including during a callback that stops us.
    void ack(int seq,int rev,boolean applied){
        if(closed||seq<=0||seq!=pendingSeq||rev!=pendingRev)return;
        pendingSeq=0;
        if(!peer.send("{\"type\":\"ack\",\"seq\":"+seq+",\"rev\":"+rev+",\"applied\":"+applied+
                (staleBeforeDispatch&&!applied?",\"stale\":true":"")+"}"))
            error("连接中断，已停止");
    }
    // Empty text supersedes the previous task immediately when the editor opens.
    boolean instruction(String text){
        if(closed||!ready||!textMode||text==null||text.length()>500)return false;
        int id=instructionId+1;
        String message="{\"type\":\"instruction\",\"id\":"+id+",\"text\":"+JSONObject.quote(text)+"}";
        if(!peer.send(message)){error("发送指令失败，连接已中断");return false;}
        instructionId=id;
        issuedAt=now();
        Log.i(TAG,"text iid="+id+" cancel="+text.isEmpty());
        return true;
    }
    private void tick(){
        if(!peer.send("{\"type\":\"tick\",\"rev\":"+revision+",\"at\":"+now()+"}"))error("连接中断，已停止");
    }
    private final Runnable pulse=new Runnable(){
        public void run(){
            if(closed||!ready)return;
            if(now()-lastReply>11500){error("后端未返回结果，已停止");return;}
            tick();
            if(!closed)main.postDelayed(this,150);
        }
    };
    void message(String text){
        if(closed||!open)return;
        try{
            JSONObject m=new JSONObject(text);
            String kind=m.getString("type");
            if("ready".equals(kind)&&!ready){
                int step=m.getInt("step");
                if(textMode&&!"text".equals(m.optString("input"))){error("当前后端不支持文字指令");return;}
                if(step!=400&&step!=500&&step!=1000)throw new JSONException("step");
                ready=true;lastReply=now();
                Log.i(TAG,"ready mode="+mode+" target="+config.kind+(textMode?" input=text":" step_ms="+step)+" setup_ms="+(now()-started));
                pulse.run();if(closed)return;
                if(projection!=null){
                    // The foreground service rechecks the selected window here.
                    // A failed check closes us before any token or microphone use.
                    owner.ready(step);
                    if(closed)return;
                    peer.media(projection,width,height,microphone,!microphone);
                    projection=null;
                }else{
                    peer.media(null,width,height,microphone,textMode);
                    owner.ready(step); // the board supplies its first frame immediately
                }
            }else if("action".equals(kind)&&ready){
                int seq=m.getInt("seq"),rev=m.getInt("rev"),compute=m.getInt("ms"),v=m.getInt("video"),au=m.getInt("audio");
                long at=m.getLong("at"),age=now()-at;
                boolean target="target".equals(mode);
                if(seq<=lastSeq||compute<0||v<1||au<((target||textMode)?0:1))return;
                int units=seq-lastSeq;
                // Text mode numbers events. Other modes may merge audio blocks.
                lastSeq=seq;lastReply=now();responses++;
                queueMs=Math.max(0,m.optInt("queue_ms",0));
                phase=m.optString("phase","");
                caption=m.optString("caption","");
                String action=m.getString("action");
                if(!"WAIT".equals(action)){pendingSeq=seq;pendingRev=rev;}
                if(!action.matches("WAIT|STOP")&&!("board".equals(mode)&&action.matches("LEFT|RIGHT"))&&
                    !(target&&action.matches("TAP:坐标@(?:[0-9]{1,3}|1000),(?:[0-9]{1,3}|1000)"))&&
                    !("screen".equals(mode)&&action.matches("TAP:[^\\p{Cntrl}]{1,1000}")))
                    action="WAIT";
                Log.i(TAG,"seq="+seq+" video="+v+" audio_ms="+au+" compute_ms="+compute+" tick_age_ms="+age
                    +" queue_ms="+queueMs+" prep_ms="+m.optInt("prep_ms",0)+" sync_ms="+m.optInt("sync_ms",0)
                    +" streamed="+m.optBoolean("streamed",false)+" decoding="+"decoding".equals(phase)
                    +" units="+units+" result="+(action.startsWith("TAP:")?"TAP":action)+" fresh="+(rev==revision));
                staleBeforeDispatch=textMode&&rev!=revision&&action.startsWith("TAP:")&&
                        m.optInt("iid",-1)==instructionId;
                if(!target&&!"STOP".equals(action)&&(rev!=revision||age<0||age>MAX_AGE_MS||"t".equals(config.kind)))action="WAIT";
                if(textMode){
                    if(m.optInt("iid",-1)!=instructionId){
                        if(pendingSeq==seq)ack(seq,rev,false);
                        return;
                    }
                    if(!"WAIT".equals(action)) Log.i(TAG,"text result iid="+instructionId+
                            " seq="+seq+" since_send_ms="+(now()-issuedAt)+
                            " ctx="+m.optInt("ctx",-1)+" frame_id="+m.optInt("frame_id",-1)+
                            " injections="+m.optInt("injections",-1)+" ctx_tokens="+m.optInt("ctx_tokens",-1)+
                            " prev_seq="+m.optInt("prev_seq",0)+" first_token_ms="+m.optInt("first_token_ms",0)+
                            " pre_ack_frames="+m.optInt("pre_ack_frames",0)+
                            " pre_ack_tokens="+m.optInt("pre_ack_tokens",0)+
                            " pre_ack_candidates="+m.optInt("pre_ack_candidates",0)+
                            " during_decode="+m.optInt("during_decode",0)+
                            " context_rollovers="+m.optInt("context_rollovers",0));
                }
                int before=revision;
                try{
                    owner.action(seq,rev,action,age,compute,v,au);
                }finally{
                    // Board clicks synchronously advance the board revision. All
                    // other listeners explicitly acknowledge accepted actions.
                    if(pendingSeq==seq)ack(seq,rev,"board".equals(mode)&&before!=revision);
                }
            }else if("error".equals(kind)){String reason=m.optString("reason","");
                switch(reason){
                    case "推理积压，请增大音频分片": case "画面或同步消息中断": case "等待模型或画面超时":
                    case "接收音视频失败": case "模型连接或推理失败":case "控制消息无效":error(reason);break;
                    default:error("推理端已停止，请检查音画和模型状态");
                }}
            else error("收到异常控制消息");
        }catch(JSONException e){error("收到无效的动作消息");}
    }
    void error(String msg){
        if(closed)return;
        close();owner.error(msg);
    }
    void close(){
        if(closed)return;
        if(pendingSeq!=0)ack(pendingSeq,pendingRev,false);
        if(closed)return;
        closed=true;ready=false;main.removeCallbacksAndMessages(null);
        if(open)peer.send("{\"type\":\"stop\"}");
        projection=null;
        if(transport!=null)transport.dispose();
        Log.i(TAG,"session ended responses="+responses+" last_seq="+lastSeq);
    }
}
