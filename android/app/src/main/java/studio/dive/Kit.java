package studio.dive;

import android.content.*;
import android.graphics.*;
import android.graphics.drawable.*;
import android.view.*;
import android.widget.*;
import android.view.inputmethod.*;

final class Kit {
    static final int INK=0xff111820, BLUE=0xff1166f6, GREY=0xff697382, LINE=0xffedf0f4, SOFT=0xfff4f6fa, WHITE=Color.WHITE;
    static int dp(Context c, float d){return Math.round(d*c.getResources().getDisplayMetrics().density);}
    static GradientDrawable shape(Context c,int col,int r){
        GradientDrawable g=new GradientDrawable(); g.setCornerRadius(dp(c,r));g.setColor(col);return g;
    }
    static void hit(View v,int color,int radius,Runnable r){
        v.setBackground(new RippleDrawable(android.content.res.ColorStateList.valueOf(0x25899bbb),shape(v.getContext(),color,radius),shape(v.getContext(),WHITE,radius)));
        v.setOnClickListener(w->r.run()); v.setFocusable(true);
    }
    static TextView label(Context c,String s,int size,int color,boolean bold){
        TextView v=new TextView(c);v.setText(s); v.setTextSize(size); v.setTextColor(color);
        v.setIncludeFontPadding(false);v.setGravity(Gravity.CENTER_VERTICAL);
        if(bold) v.setTypeface(Typeface.create("sans-serif-medium",Typeface.BOLD));
        return v;
    }
    static LinearLayout stack(Context c, boolean vert){
        LinearLayout v=new LinearLayout(c); v.setOrientation(vert?1:0);v.setGravity(Gravity.CENTER_VERTICAL);return v;
    }
    static void add(LinearLayout p,View v,int w,int h,float weight){
        p.addView(v,new LinearLayout.LayoutParams(w<0?w:dp(p.getContext(),w),h<0?h:dp(p.getContext(),h),weight));
    }
    static void gap(LinearLayout p,int n){add(p,new Space(p.getContext()),n,n,0);}
    static void place(FrameLayout p,View v,int w,int h,int grav,int x,int y){
        Context c=p.getContext();FrameLayout.LayoutParams lp=new FrameLayout.LayoutParams(w<0?w:dp(c,w),h<0?h:dp(c,h),grav);
        if((grav&7)==5)lp.rightMargin=dp(c,x);else lp.leftMargin=dp(c,x);
        if((grav&112)==80)lp.bottomMargin=dp(c,y);else lp.topMargin=dp(c,y);p.addView(v,lp);
    }
    static void pad(View v,int x,int y){int a=dp(v.getContext(),x),b=dp(v.getContext(),y);v.setPadding(a,b,a,b);}
    static void hide(View v){v.clearFocus();v.getContext().getSystemService(InputMethodManager.class).hideSoftInputFromWindow(v.getWindowToken(),0);}
    static final class Glyph extends View {
        final String icon;final int color;final float sz;final Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);
        Glyph(Context c,String icon,int color,int size){super(c);this.icon=icon;this.color=color;sz=size;}
        void line(Canvas c,float... xy){Path a=new Path();a.moveTo(xy[0],xy[1]);for(int i=2;i<xy.length;i+=2)a.lineTo(xy[i],xy[i+1]);c.drawPath(a,p);}
        @Override protected void onDraw(Canvas c){
            float s=dp(getContext(),sz)/24f;c.translate(getWidth()/2f-12*s,getHeight()/2f-12*s);c.scale(s,s);
            p.setStyle(Paint.Style.STROKE);p.setStrokeCap(Paint.Cap.ROUND);p.setStrokeJoin(Paint.Join.ROUND);p.setColor(color);p.setStrokeWidth(1.8f);
            switch(icon){
                case "close":line(c,6,6,18,18);line(c,6,18,18,6);break;
                case "stop": p.setStyle(Paint.Style.FILL);c.drawRoundRect(5,5,19,19,3,3,p);break;
                case "cursor":p.setStyle(Paint.Style.FILL_AND_STROKE);line(c,3,2,21,10,13,13,10,21,3,2);break;
                case "focus": for(int i=0;i<4;i++){line(c,3,8,3,5,5,3,8,3);c.rotate(90,12,12);}c.drawCircle(12,12,3,p);break;
                case "grid": for(int i=0;i<2;i++) for(int j=0;j<2;j++)c.drawRoundRect(3+i*10,3+j*10,10+i*10,10+j*10,2,2,p);break;
                case "volume":for(int i=0;i<5;i++){float k=new float[]{3,6,9,5,2}[i];line(c,4+4*i,12-k,4+4*i,12+k);}break;
                case "right":line(c,9,6,15,12,9,18);break;
            }
        }
    }
    static Glyph button(Context c,String icon,String desc,int color,Runnable action){
        Glyph v=new Glyph(c,icon,color,22);hit(v,0,30,action);v.setContentDescription(desc);return v;
    }
    static final class Orb extends View {
        boolean live,still;Paint p=new Paint(Paint.ANTI_ALIAS_FLAG|Paint.FILTER_BITMAP_FLAG);
        private static Bitmap sky;
        Orb(Context c){super(c);if(sky==null)sky=BitmapFactory.decodeResource(getResources(),R.drawable.sky);}
        @Override protected void onDraw(Canvas c){
            float r=getWidth()*.48f, t=android.os.SystemClock.uptimeMillis()/950f;
            c.translate(getWidth()/2f,getHeight()/2f);c.scale(r,r);
            p.setShader(new RadialGradient(-.3f,.3f,1.45f,new int[]{0xffccfaff,0xff179afa,0xff204ef5},null,Shader.TileMode.CLAMP));
            c.drawCircle(0,0,1,p);
            c.save();Path path=new Path();path.addCircle(0,0,1,Path.Direction.CW);c.clipPath(path);
            p.setShader(null);c.rotate((float)Math.sin(t*.65)*14);
            float x=(float)Math.sin(t*.6)*.23f;
            c.drawBitmap(sky,null,new RectF(-2.45f+x,-1.36f,1.6f+x,1.06f),p);c.restore();
            p.setShader(new RadialGradient(0,-.1f,1.11f,new int[]{0x000082ff,0x002071ff,0x8844bfff,0xeeedfbff},new float[]{0,.58f,.87f,1},Shader.TileMode.CLAMP));
            c.drawCircle(0,0,1,p);p.setShader(null);
            if(!still && isShown())postInvalidateDelayed(live?25:65);
        }
    }
}
