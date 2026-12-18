package studio.dive;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.*;
import android.graphics.drawable.Drawable;
import android.os.*;
import android.view.*;
import android.widget.*;
import java.util.ArrayList;
import static studio.dive.Kit.*;

/** Only the currently displayed six-tile canvas can be sent. No system screen capture. */
public final class RtcLauncher extends Activity implements RtcSession.Listener {
    private final ArrayList<String> names=new ArrayList<>();
    private final ArrayList<ComponentName> apps=new ArrayList<>();
    private final Handler loop=new Handler(Looper.getMainLooper());
    private final Rect visible=new Rect();
    private ImageView grid;
    private Bitmap pageImage;
    private TextView prev,next,number,state,start,hint;
    private Orb orb;
    private RtcSession rtc;
    private RtcConfig route;
    private boolean resumed;
    private int page,revision;
    private long nextFrame;
    private final BroadcastReceiver off=new BroadcastReceiver(){
        public void onReceive(Context c,Intent i){end("已锁屏，停止共享");}
    };

    @Override protected void onCreate(Bundle saved){
        super.onCreate(saved);
        boolean wide=getResources().getConfiguration().orientation==Configuration.ORIENTATION_LANDSCAPE;
        LinearLayout root=stack(this,!wide);
        LinearLayout content=wide?stack(this,true):root;
        LinearLayout controls=wide?stack(this,true):root;
        if(wide){
            add(root,content,0,-1,1.5f);gap(root,18);add(root,controls,0,-2,1);
        }
        root.setBackgroundColor(WHITE);
        root.setOnApplyWindowInsetsListener((v,i)->{
            int edge=dp(this,18);
            v.setPadding(edge+i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),
                edge+i.getSystemWindowInsetRight(),dp(this,14)+i.getSystemWindowInsetBottom());
            return i;
        });
        LinearLayout nav=stack(this,false);
        add(nav,label(this,"语音打开应用",24,INK,true),0,-2,1);
        add(nav,button(this,"close","返回",INK,this::finish),48,48,0);
        add(content,nav,-1,wide?48:60,0);
        hint=label(this,"",15,GREY,false);
        add(controls,hint,-1,-2,0);gap(controls,12);
        grid=new ImageView(this);
        grid.setScaleType(ImageView.ScaleType.FIT_CENTER);
        add(content,grid,-1,0,1);
        LinearLayout pager=stack(this,false);
        prev=control("上一页",()->showPage(page-1));
        next=control("下一页",()->showPage(page+1));
        number=label(this,"",14,GREY,true);number.setGravity(Gravity.CENTER);
        add(pager,prev,88,44,0);add(pager,number,0,-2,1);add(pager,next,88,44,0);
        add(content,pager,-1,60,0);
        LinearLayout line=stack(this,false);
        orb=new Orb(this);add(line,orb,32,32,0);gap(line,10);
        state=label(this,"",16,INK,true);add(line,state,0,-2,1);
        add(controls,line,-1,-2,0);gap(controls,8);
        TextView note=label(this,"点开始后，仅本页网格画面和麦克风声音会发往你配对的云端。识别到应用名后会直接打开并停止共享。",13,GREY,false);
        note.setLineSpacing(dp(this,2),1);
        add(controls,note,-1,-2,0);gap(controls,14);
        start=label(this,"开始语音",17,WHITE,true);start.setGravity(Gravity.CENTER);
        start.setFilterTouchesWhenObscured(true);
        hit(start,INK,28,()->{if(rtc==null)begin();else end("已停止共享");});
        add(controls,start,-1,54,0);
        setContentView(root);
        IntentFilter filter=new IntentFilter(Intent.ACTION_SCREEN_OFF);
        if(Build.VERSION.SDK_INT>=33)registerReceiver(off,filter,Context.RECEIVER_NOT_EXPORTED);
        else registerReceiver(off,filter);
        OmniExternal.launchers(this,names,apps);
        for(int i=names.size()-1;i>=0;i--){
            String s=names.get(i);
            if(s.trim().isEmpty()||!s.equals(s.trim())||s.length()>32||
                    s.matches("(?s).*[\\p{Cc}\\p{Cf}\\p{Zl}\\p{Zp}].*")){
                names.remove(i);apps.remove(i);
            }
        }
        showPage(0);
    }

    private TextView control(String title,Runnable action){
        TextView t=label(this,title,14,BLUE,true);
        t.setGravity(Gravity.CENTER);hit(t,0xffeef5ff,22,action);
        return t;
    }
    private void enable(View v,boolean yes){v.setEnabled(yes);v.setAlpha(yes?1f:.35f);}
    private void showPage(int p){
        if(rtc!=null||p<0||p>Math.max(0,(names.size()-1)/6))return;
        page=p;revision++;
        int pages=Math.max(1,(names.size()+5)/6);
        enable(prev,p>0);enable(next,p+1<pages);enable(start,!names.isEmpty());
        number.setText((page+1)+"  /  "+pages);
        hint.setText(names.isEmpty()?"未找到可用应用":"试着说「打开"+names.get(page*6)+"」");
        state.setText(names.isEmpty()?"没有可选应用":"尚未共享");
        boolean wide=getResources().getConfiguration().orientation==Configuration.ORIENTATION_LANDSCAPE;
        int columns=wide?3:2, height=208;
        // The same isolated bitmap is presented and transmitted. It contains no other UI.
        pageImage=Bitmap.createBitmap(320*columns,height*(6/columns),Bitmap.Config.ARGB_8888);
        Canvas c=new Canvas(pageImage);c.drawColor(WHITE);
        Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG);
        paint.setTextAlign(Paint.Align.CENTER);
        paint.setTypeface(Typeface.create("sans-serif-medium",Typeface.BOLD));
        StringBuilder description=new StringBuilder();
        for(int j=0;j<6&&page*6+j<names.size();j++){
            int i=page*6+j,x=320*(j%columns),y=height*(j/columns);
            paint.setColor(SOFT);c.drawRoundRect(x+7,y+7,x+313,y+height-7,34,34,paint);
            Drawable icon;
            try{icon=getPackageManager().getActivityIcon(apps.get(i));}
            catch(PackageManager.NameNotFoundException e){icon=getPackageManager().getDefaultActivityIcon();}
            int side=90,top=y+24;
            icon.setBounds(x+160-side/2,top,x+160+side/2,top+side);icon.draw(c);
            String label=names.get(i);
            paint.setColor(INK);paint.setTextSize(36);
            float w=paint.measureText(label);
            if(w>380){
                int split=label.offsetByCodePoints(0,label.codePointCount(0,label.length())/2);
                String a=label.substring(0,split),b=label.substring(split);
                paint.setTextSize(Math.min(30,36*276/Math.max(paint.measureText(a),paint.measureText(b))));
                c.drawText(a,x+160,y+149,paint);c.drawText(b,x+160,y+183,paint);
            }else{
                if(w>276)paint.setTextSize(36*276/w);
                c.drawText(label,x+160,y+height-38,paint);
            }
            if(j>0)description.append("、");
            description.append(label);
        }
        grid.setImageBitmap(pageImage);
        grid.setContentDescription(description.toString());
    }

    private boolean unlocked(){
        return resumed&&!isFinishing()&&!isDestroyed()&&getSystemService(PowerManager.class).isInteractive()
            &&!getSystemService(KeyguardManager.class).isKeyguardLocked();
    }
    private boolean foreground(){
        return unlocked()&&hasWindowFocus()&&grid.isShown()&&grid.getLocalVisibleRect(visible)
            &&visible.width()==grid.getWidth()&&visible.height()==grid.getHeight();
    }
    private void begin(){
        if(rtc!=null||names.isEmpty()||!foreground())return;
        route=RtcConfig.active;
        if(route==null||!route.canShare()||route.expired()){
            state.setText("请先返回 WebRTC 页面配对云端模型");return;
        }
        if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED){
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},64);return;
        }
        try{
            rtc=new RtcSession(this,route,this);
            start.setText("停止共享");orb.live=true;
            rtc.start("screen",true,null,pageImage.getWidth(),pageImage.getHeight());
        }catch(RuntimeException e){end("连接失败，请检查配对");}
    }
    @Override public void onRequestPermissionsResult(int req,String[] permissions,int[] grants){
        super.onRequestPermissionsResult(req,permissions,grants);
        if(req==64)state.setText(grants.length>0&&grants[0]==PackageManager.PERMISSION_GRANTED?
                "麦克风已授权，请点开始":"需要麦克风权限才能使用语音");
    }
    private boolean sharing(){
        if(rtc==null)return false;
        if(!foreground()||RtcConfig.active!=route||route.expired()){
            end("页面或配对已改变，已停止");return false;
        }
        return true;
    }
    public void status(String s){if(rtc!=null)state.setText(s);}
    public void error(String s){end(s);}
    public void ready(int step){
        if(!sharing())return;
        state.setText("正在听 · 说出本页应用名称");
        rtc.revision(revision);
        nextFrame=SystemClock.uptimeMillis();frame();
        if(rtc!=null)loop.postDelayed(()->end("本次语音已结束"),90000);
    }
    private void frame(){
        if(!sharing())return;
        rtc.frame(pageImage);
        nextFrame=Math.max(nextFrame+67,SystemClock.uptimeMillis()+1);
        loop.postAtTime(this::frame,nextFrame);
    }
    public void action(int seq,int rev,String value,long age,int compute,int video,int audio){
        if(!sharing())return;
        if("STOP".equals(value)){end("已停止共享");return;}
        if(age<0||age>RtcSession.MAX_AGE_MS||rev!=revision||!value.startsWith("TAP:"))return;
        String label=value.substring(4);
        if(label.startsWith("打开@"))label=label.substring(3);
        int index=-1;
        for(int i=0;i<names.size();i++){
            if(names.get(i).equalsIgnoreCase(label)){index=i;break;}
        }
        if(index<0){state.setText("请说出应用名");return;}
        ComponentName target=apps.get(index);
        if(!foreground()||!unlocked()){end("已停止共享");return;}
        // Acknowledge acceptance, then detach all media before leaving this page.
        rtc.ack(seq,rev,true);
        if(rtc==null)return;
        end("已停止共享");
        if(!foreground()||!unlocked())return;
        try{startActivity(Intent.makeMainActivity(target));}
        catch(RuntimeException e){state.setText("应用不可用，请重新进入");}
    }

    private void end(String reason){
        if(rtc==null)return;
        RtcSession old=rtc;rtc=null;loop.removeCallbacksAndMessages(null);old.close();
        orb.live=false;state.setText(reason);start.setText("开始语音");
    }
    @Override public boolean dispatchTouchEvent(MotionEvent e){
        if(rtc!=null&&e.getActionMasked()==MotionEvent.ACTION_DOWN){
            end("触屏接管，已停止共享");return true;
        }
        return super.dispatchTouchEvent(e);
    }
    @Override public void onBackPressed(){end("已停止共享");super.onBackPressed();}
    @Override public void onWindowFocusChanged(boolean focus){
        super.onWindowFocusChanged(focus);if(!focus)end("已停止共享");
    }
    @Override protected void onResume(){super.onResume();resumed=true;}
    @Override protected void onPause(){resumed=false;end("已停止共享");super.onPause();}
    @Override protected void onDestroy(){end("已停止共享");unregisterReceiver(off);super.onDestroy();}
}
