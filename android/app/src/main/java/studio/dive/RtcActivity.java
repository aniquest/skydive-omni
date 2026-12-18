package studio.dive;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.graphics.*;
import android.os.*;
import android.text.InputType;
import android.util.Log;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.util.*;
import static studio.dive.Kit.*;

/** Foreground lab. Only board pixels are shared. External apps require a new system projection. */
public final class RtcActivity extends Activity {
    private TextView route, state, info, fps, count, latency, pairing, share, clockLabel;
    private LinearLayout controls, history;
    private OmniBoard board;
    private Orb orb;
    private Run current;
    private boolean resumed;
    private static final String TAG="DiveRTC";
    private static final boolean[] RED={true,true,false,false};
    private static final int ROUND=7600;
    private final BroadcastReceiver off=new BroadcastReceiver(){
        public void onReceive(Context c,Intent i){end("已锁屏，停止共享");}
    };
    private static long now(){return SystemClock.elapsedRealtime();}
    @Override public void onCreate(Bundle b){
        super.onCreate(b);
        if(Build.VERSION.SDK_INT>=30)getWindow().setDecorFitsSystemWindows(false);
        if(Build.VERSION.SDK_INT>=29)getWindow().setNavigationBarContrastEnforced(false);
        LinearLayout root=stack(this,true);root.setBackgroundColor(WHITE);
        root.setOnApplyWindowInsetsListener((v,i)->{v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());return i;});
        LinearLayout nav=stack(this,false);pad(nav,10,0);
        add(nav,button(this,"close","返回",INK,this::finish),43,48,0);
        add(nav,label(this,"Dive  /  WebRTC",17,INK,true),0,-2,1);
        pairing=chip("配对后端",BLUE,0xffeaf3ff,this::pair);add(nav,pairing,-2,36,0);
        gap(nav,6);add(root,nav,-1,55,0);
        ScrollView scroll=new ScrollView(this);scroll.setVerticalScrollBarEnabled(false);
        LinearLayout content=stack(this,true);pad(content,20,0);
        scroll.addView(content,-1,-2);add(root,scroll,-1,0,1);
        gap(content,10);
        LinearLayout title=stack(this,false);
        add(title,label(this,"实时视听",27,INK,true),0,-2,1);
        share=chip("共享屏幕",0xff136c60,0xffe8f6f2,this::share);
        add(title,share,-2,36,0);add(content,title,-1,-2,0);
        gap(content,8);route=label(this,"",13,GREY,false);add(content,route,-1,-2,0);
        gap(content,14);board=new OmniBoard(this,this::clicked);add(content,board,-1,-2,0);
        gap(content,12);
        LinearLayout numbers=stack(this,false);numbers.setBackground(shape(this,SOFT,17));
        fps=metric(numbers,"实收视频 fps");count=metric(numbers,"返回次数");latency=metric(numbers,"单次计算 ms");
        add(content,numbers,-1,72,0);
        gap(content,17);
        LinearLayout status=stack(this,false);orb=new Orb(this);add(status,orb,45,45,0);gap(status,12);
        LinearLayout msg=stack(this,true);
        state=label(this,"等待开始",17,INK,true);info=label(this,"",13,GREY,false);
        add(msg,state,-1,-2,0);gap(msg,4);add(msg,info,-1,-2,0);add(status,msg,0,-2,1);
        add(content,status,-1,-2,0);gap(content,18);
        LinearLayout caption=stack(this,false);add(caption,label(this,"操作记录",15,INK,true),0,-2,1);
        clockLabel=label(this,"语音开始到点击",12,GREY,false);
        add(caption,clockLabel,-2,-2,0);add(content,caption,-1,-2,0);
        gap(content,5);history=stack(this,true);add(content,history,-1,-2,0);
        row("等待模型返回动作","",GREY);
        LinearLayout footer=stack(this,true);pad(footer,20,12);
        TextView note=label(this,"这里仅传输红蓝测试区与所选音频。样例原声约 2.7 秒，从开口开始计时。开启麦克风后可说「点红色」「点蓝色」。",12,GREY,false);
        note.setLineSpacing(dp(this,2),1);add(footer,note,-1,-2,0);
        gap(footer,12);controls=stack(this,false);add(footer,controls,-1,52,0);add(root,footer,-1,-2,0);
        setContentView(root);
        if(Build.VERSION.SDK_INT>=30&&getWindow().getInsetsController()!=null){
            int flags=WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS|WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
            getWindow().getInsetsController().setSystemBarsAppearance(flags,flags);
        }
        IntentFilter f=new IntentFilter(Intent.ACTION_SCREEN_OFF);
        if(Build.VERSION.SDK_INT>=33)registerReceiver(off,f,Context.RECEIVER_NOT_EXPORTED);
        else registerReceiver(off,f);
        RtcVault.restore(this);refresh();buttons();
        if(getIntent().getBooleanExtra("pair",false)&&b==null)root.post(this::pair);
    }
    private TextView chip(String title,int fg,int bg,Runnable action){
        TextView t=label(this,title,14,fg,true);pad(t,13,0);t.setGravity(Gravity.CENTER);
        hit(t,bg,24,action);return t;
    }
    private TextView metric(LinearLayout line,String key){
        LinearLayout col=stack(this,true);
        TextView v=label(this,"—",20,INK,true);v.setGravity(Gravity.CENTER);
        TextView name=label(this,key,11,GREY,false);name.setGravity(Gravity.CENTER);
        add(col,v,-1,-2,0);gap(col,3);add(col,name,-1,-2,0);add(line,col,0,-2,1);return v;
    }
    private void refresh(){
        RtcConfig c=RtcConfig.active;
        route.setText(c==null?"WebRTC 后端  ·  尚未配对":c.label()+"   ·   VP8  /  Opus");
        pairing.setText(c==null?"配对后端":"更换后端");
        info.setText(c==null?"先输入后端生成的临时配对串":c.forwarded()?
            "Mac 仅转发加密包 · 未收音":"开始后建立加密连接");
        share.setVisibility(c==null||c.canShare()?View.VISIBLE:View.GONE);
    }
    private void buttons(){
        controls.removeAllViews();
        pairing.setEnabled(current==null);share.setEnabled(current==null);
        if(current!=null){
            add(controls,chip("停止会话",WHITE,INK,()->end("手动停止")),0,-1,1);
        }else{
            add(controls,chip("样例测试",BLUE,0xffe8f2ff,()->begin(false)),0,-1,1);gap(controls,10);
            add(controls,chip("麦克风",WHITE,INK,()->begin(true)),0,-1,1);
        }
    }
    private void row(String text,String time,int color){
        LinearLayout line=stack(this,false);
        add(line,label(this,text,13,color,false),0,-2,1);
        add(line,label(this,time,13,GREY,false),-2,-2,0);
        history.addView(line,0,new LinearLayout.LayoutParams(-1,dp(this,29)));
        if(history.getChildCount()>4)history.removeViewAt(4);
    }
    private void pair(){
        if(current!=null)return;
        EditText input=new EditText(this);input.setHint("粘贴临时配对串");input.setSingleLine();
        input.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_PASSWORD);
        input.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS);
        input.setSaveEnabled(false);
        LinearLayout body=stack(this,true);pad(body,24,8);add(body,input,-1,54,0);
        AlertDialog d=new AlertDialog.Builder(this).setTitle("配对 WebRTC 后端")
            .setMessage("可直连云 GPU，也可使用 Colab · 直连、Colab · 加密转发或仅测试传输。请只使用自己的临时配对串，手机加密记住临时配对，打开 Dive 时自动连接，可在首页解除。")
            .setView(body).setPositiveButton("使用",null).setNegativeButton("取消",null)
            .create();
        d.setOnShowListener(x->d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            try{
                RtcConfig next=new RtcConfig(input.getText().toString());
                input.setText("");hide(input);d.dismiss();
                if(next.forwarded()){
                    new AlertDialog.Builder(this).setTitle(next.label())
                        .setMessage("同意让 Mac 仅转发手机与 Colab 之间的加密数据包？\n\n打开 Dive 时自动连接。点麦克风才会收音，共享其他应用需另行授权。可在首页解除配对。")
                        .setNegativeButton("取消",null)
                        .setPositiveButton("同意加密转发",(dialog,which)->paired(next)).show();
                }else paired(next);
            }catch(IllegalArgumentException e){
                input.setError(input.getText().toString().trim().endsWith(":l")
                    ?"已停用本机推理，请使用云端或仅传输测试配对串":"无效的配对串，请检查格式和配对方式");
            }
        }));
        input.setImeOptions(android.view.inputmethod.EditorInfo.IME_ACTION_DONE);
        input.setOnEditorActionListener((v,action,event)->{
            if(action==android.view.inputmethod.EditorInfo.IME_ACTION_DONE||(event!=null&&event.getKeyCode()==KeyEvent.KEYCODE_ENTER)){
                if(event==null||event.getAction()==KeyEvent.ACTION_DOWN)d.getButton(AlertDialog.BUTTON_POSITIVE).performClick();
                return true;
            }
            return false;
        });
        d.getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);d.show();input.requestFocus();
    }
    private void paired(RtcConfig config){
        RtcStandby.release();
        boolean saved=RtcVault.save(this,config);
        refresh();buttons();state.setText(config.label()+" · 已载入");
        if(!saved)Toast.makeText(this,"仅本次进程使用配对信息",Toast.LENGTH_LONG).show();
        if(getIntent().getBooleanExtra("pair",false)){finish();return;}
        RtcStandby.connect(this,config,msg->{if(resumed&&current==null)state.setText(msg);});
    }
    private void share(){
        if(current!=null)return;
        if(RtcVault.restore(this)==null){pair();return;}
        if(!RtcConfig.active.canShare()){state.setText("传输测试不支持应用共享");return;}
        if(Build.VERSION.SDK_INT<34){state.setText("共享屏幕需要 Android 14 或更高版本");return;}
        RtcShare.choose(this,RtcConfig.active);
    }
    private boolean foreground(){
        return resumed&&hasWindowFocus()&&!isFinishing()&&!getSystemService(KeyguardManager.class).isKeyguardLocked()
            &&getSystemService(PowerManager.class).isInteractive();
    }
    private void begin(boolean mic){
        if(current!=null||!foreground())return;
        if(RtcVault.restore(this)==null){pair();return;}
        if(mic&&"t".equals(RtcConfig.active.kind)){state.setText("传输测试只发送样例音频");return;}
        if(mic&&checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=0){
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},94);return;
        }
        Run r=new Run(mic);
        if(!mic)try{r.clips=new byte[][]{read("red"),read("blue")};}catch(IOException e){state.setText("样例读取失败");return;}
        current=r;history.removeAllViews();buttons();latency.setText("—");fps.setText("—");count.setText("0");
        clockLabel.setText(mic?"同步标记到点击":"语音开始到点击");
        info.setText("媒体尚未发送");board.setKeepScreenOn(true);orb.live=true;
        r.rtc=new RtcSession(this,RtcConfig.active,r);r.rtc.start("board",mic,null,512,224);
    }
    private byte[] read(String id)throws IOException{
        try(InputStream in=getAssets().open("omni/"+id+".pcm");ByteArrayOutputStream out=new ByteArrayOutputStream()){
            byte[] buf=new byte[4096];int n;while((n=in.read(buf))>0)out.write(buf,0,n);return out.toByteArray();
        }
    }
    private void end(String why){
        Run r=current;if(r==null)return;
        current=null;r.loop.removeCallbacksAndMessages(null);r.rtc.close();orb.live=false;
        board.setKeepScreenOn(false);buttons();state.setText(why);
        info.setText("已停止采集  ·  收到 "+r.v+" 帧  /  "+(r.a/1000.0)+" 秒音频");
        Log.i(TAG,"finished sample="+!r.mic+" score="+r.score+" clicks="+r.clicks+" video="+r.v+" audio="+r.a+" elapsed_ms="+(r.started==0?0:now()-r.started));
    }
    private void clicked(boolean left,boolean red,boolean model){
        Run r=current;
        String side=(left?"左侧":"右侧")+(red?"红色":"蓝色");
        if(!model||r==null){if(r!=null)end("已手动接管");row("手动  ·  "+side,"",GREY);return;}
        boolean ok=r.mic||red==RED[r.round];
        if(!r.mic){r.acted=true;if(ok)r.score++;}
        r.clicks++;r.lastTap=now();r.rtc.revision(board.revision);
        row((r.mic?"模型":"第 "+(r.round+1)+" 轮 "+(ok?"✓":"×"))+"  ·  "+side,(r.mic?r.age:r.lastTap-r.onset)+" ms",ok?0xff07745b:0xffb62330);
        Log.i(TAG,"clicked seq="+r.seq+" round="+(r.round+1)+" left="+left+" red="+red+
            " age_ms="+r.age+" onset_ms="+(r.mic?-1:now()-r.onset)+" sample_ok="+(!r.mic&&ok));
        state.setText("已点击"+side);
    }
    private final class Run implements RtcSession.Listener {
        final Handler loop=new Handler(Looper.getMainLooper());
        final boolean mic;
        final RtcConfig config=RtcConfig.active;
        RtcSession rtc;byte[][] clips;
        long started,age,onset,lastTap,nextFrame;boolean acted;int round,score,v,a,clicks,seq,step;
        Run(boolean mic){this.mic=mic;}
        public void status(String s){if(current==this)state.setText(s);}
        public void error(String msg){if(current==this)end(msg);}
        public void ready(int chunk){
            if(current!=this)return;
            started=now();step=chunk;nextFrame=SystemClock.uptimeMillis();rtc.revision(board.revision);
            state.setText(mic?"正在听":"等待语音样例");
            route.setText(config.label()+"  ·  VP8 + Opus  ·  "+chunk+" ms / 块");
            frame();
            if(!mic)loop.postDelayed(this::question,820);
            else loop.postDelayed(()->end("本次 90 秒试用已结束"),90000);
        }
        void frame(){
            if(current!=this)return;
            if(!foreground()){end("已离开测试页");return;}
            Bitmap b=board.snapshot();rtc.frame(b);b.recycle();
            nextFrame=Math.max(nextFrame+65,SystemClock.uptimeMillis()+1);
            loop.postAtTime(this::frame,nextFrame);
        }
        void question(){
            if(current!=this)return;
            acted=false;onset=now();board.revision++;rtc.revision(board.revision);
            state.setText("第 "+(round+1)+" / 4 轮   ·   点"+(RED[round]?"红色":"蓝色"));
            rtc.pcm(clips[RED[round]?0:1]);
            Log.i(TAG,"question="+(round+1)+" offset_ms="+(onset-started));
            loop.postDelayed(()->{
                if(current!=this)return;
                if(!acted)row("第 "+(round+1)+" 轮  ·  未点击","—",GREY);
                if(++round<RED.length)question();
                else end(config.kind.equals("t")?"传输测试完成":"测试完成，答对 "+score+" / 4");
            },ROUND);
        }
        public void action(int n,int rev,String action,long ageMs,int compute,int video,int audio){
            if(current!=this)return;
            if(!foreground()){end("已停止共享");return;}
            seq=n;v=video;a=audio;age=ageMs;
            fps.setText(String.format(Locale.US,"%.1f",v*1000.0/Math.max(1,now()-started)));
            count.setText(String.valueOf(rtc.responses));latency.setText(compute==0?"—":String.valueOf(compute));
            info.setText((mic?"麦克风":"样例")+" · 排队 "+rtc.queueMs+" ms · 已收 "+v+" 帧");
            if("STOP".equals(action)){end("模型已停止");return;}
            if(ageMs<0||ageMs>RtcSession.MAX_AGE_MS)return;
            if(rev!=board.revision||(!mic&&(acted||onset==0||now()-onset<550))||now()-lastTap<750)return;
            // Audio chunks are processed in order. An image revision can arrive before
            // the model has consumed any of the corresponding audio, especially via a relay.
            if(!mic && (long)n*step < onset-started+step){
                if(!"WAIT".equals(action))Log.i(TAG,"rejected previous audio seq="+n);
                return;
            }
            if("LEFT".equals(action)||"RIGHT".equals(action))board.tap(action.equals("LEFT"));
        }
    }
    @Override protected void onResume(){super.onResume();resumed=true;}
    @Override protected void onPause(){resumed=false;end("离开测试页，已停止");super.onPause();}
    @Override public void onWindowFocusChanged(boolean has){super.onWindowFocusChanged(has);if(!has)end("已停止共享");}
    @Override protected void onDestroy(){end("已停止");unregisterReceiver(off);super.onDestroy();}
}
