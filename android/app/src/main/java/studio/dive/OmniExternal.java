package studio.dive;

import android.accessibilityservice.AccessibilityService;
import android.accessibilityservice.GestureDescription;
import android.app.Activity;
import android.content.*;
import android.content.pm.*;
import android.graphics.Path;
import android.graphics.Rect;
import android.os.Bundle;
import android.util.JsonReader;
import android.util.JsonToken;
import android.view.accessibility.AccessibilityNodeInfo;
import java.io.IOException;
import java.io.StringReader;
import java.util.*;

/** Local Android actions for one verified WebRTC frame. No transport or recording here. */
final class OmniExternal {
    static void launchers(Activity a,ArrayList<String> names,ArrayList<ComponentName> targets){
        enumerate(a,names,targets);
    }
    private static void enumerate(Context context,List<String> names,List<ComponentName> targets){
        PackageManager pm=context.getPackageManager();
        List<ResolveInfo> list=new ArrayList<>(pm.queryIntentActivities(
                new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER),0));
        list.sort(new ResolveInfo.DisplayNameComparator(pm));
        Set<ComponentName> seen=new HashSet<>();
        for(ResolveInfo item:list){
            ActivityInfo ai=item.activityInfo;
            if(ai==null||!ai.exported||!ai.enabled)continue;
            ComponentName target=new ComponentName(ai.packageName,ai.name);
            String name=Scene.plain(item.loadLabel(pm));
            if(!name.isEmpty()&&seen.add(target)){names.add(name);targets.add(target);}
        }
    }
    private static boolean launch(DiveService s,String name){
        List<String> labels=new ArrayList<>();List<ComponentName> targets=new ArrayList<>();
        enumerate(s,labels,targets);
        name=Scene.plain(name);
        for(int i=0;i<labels.size();i++)if(labels.get(i).equalsIgnoreCase(name)){
            s.startActivity(Intent.makeMainActivity(targets.get(i)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            return true;
        }
        String ck=Scene.compact(name);
        if(ck.isEmpty())return false;
        for(int i=0;i<labels.size();i++)if(Scene.compact(labels.get(i)).equals(ck)){
            s.startActivity(Intent.makeMainActivity(targets.get(i)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            return true;
        }
        if(ck.length()>=2){
            int hit=-1;
            for(int i=0;i<labels.size();i++)if(Scene.compact(labels.get(i)).contains(ck)){
                if(hit!=-1){hit=-2;break;}
                hit=i;
            }
            if(hit>=0){
                s.startActivity(Intent.makeMainActivity(targets.get(hit)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                return true;
            }
        }
        return false;
    }
    static boolean apply(DiveService s,Scene scene,Rect display,String key){
        switch(key){
            case "回车":
                for(Scene.Item item:scene.items)if(item.focused&&item.edit&&scene.current(item.node))
                    return item.node.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.getId());
                return false;
            case "返回": return s.performGlobalAction(AccessibilityService.GLOBAL_ACTION_BACK);
            case "桌面": return s.performGlobalAction(AccessibilityService.GLOBAL_ACTION_HOME);
            case "最近任务": return s.performGlobalAction(AccessibilityService.GLOBAL_ACTION_RECENTS);
            case "向下滚动":case "向上滚动":return scroll(s,scene,key.equals("向下滚动"));
        }
        if(key.startsWith("打开@"))return launch(s,key.substring(3));
        if(key.startsWith("输入@"))return type(scene,key.substring(3));
        if(key.startsWith("按键组@"))return keys(s,scene,key.substring(4));
        if(key.startsWith("坐标@")||key.startsWith("长按@")||key.startsWith("双击@")||key.startsWith("滑动@"))
            return position(s,display,key);
        Scene.Item target=scene.match(key);
        return target!=null&&click(s,scene,target,target.rect.centerX(),target.rect.centerY());
    }
    private static boolean keys(DiveService s,Scene scene,String json){
        // Resolve the entire group against the verified scene before any click.
        // Preserve repeats and refuse an ambiguous or missing button.
        List<String> order=new ArrayList<>();
        Map<String,Scene.Item> targets=new HashMap<>();
        try(JsonReader reader=new JsonReader(new StringReader(json))){
            reader.beginArray();
            while(reader.hasNext()){
                if(reader.peek()!=JsonToken.STRING)return false;
                String key=Scene.plain(reader.nextString());
                if(!targets.containsKey(key)){
                    Scene.Item item=scene.keyButton(key);
                    if(item==null)return false;
                    targets.put(key,item);
                }
                order.add(key);
            }
            reader.endArray();
            if(order.isEmpty()||reader.peek()!=JsonToken.END_DOCUMENT)return false;
            for(String key:order){
                Scene.Item item=targets.get(key);
                if(!scene.keyCurrent(s.getRootInActiveWindow(),item,key)||
                        !item.button.performAction(AccessibilityNodeInfo.ACTION_CLICK))return false;
            }
            return true;
        }catch(IOException|RuntimeException e){return false;}
    }
    private static boolean click(DiveService s,Scene scene,Scene.Item item,int x,int y){
        if(item!=null){
            if(!scene.current(item.node))return false;
            if(item.button!=null){
                if(!scene.current(item.button))return false;
                if(item.button.performAction(AccessibilityNodeInfo.ACTION_CLICK))return true;
            }
        }
        return gesture(s,x,y,x,y,62,false);
    }
    private static boolean type(Scene scene,String text){
        if(text.isEmpty())return false;
        Scene.Item best=null;
        for(Scene.Item item:scene.items)if(item.edit&&item.enabled){
            if(best==null||item.focused)best=item;
            if(item.focused)break;
        }
        if(best==null||!scene.current(best.node)||!best.node.isEditable())return false;
        Bundle data=new Bundle();
        data.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE,text);
        return best.node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT,data);
    }
    private static long area(Rect r){return (long)r.width()*r.height();}
    private static boolean scroll(DiveService s,Scene scene,boolean down){
        Scene.Item best=null;
        int action=down?AccessibilityNodeInfo.ACTION_SCROLL_FORWARD:AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD;
        for(Scene.Item item:scene.items)if(item.scroll&&item.enabled&&
                (best==null||area(item.rect)>area(best.rect)))best=item;
        if(best!=null){
            if(!scene.current(best.node))return false;
            if(best.node.performAction(action))return true;
        }
        Rect r=best==null?scene.bounds:best.rect;
        int a=r.top+r.height()/4,b=r.bottom-r.height()/4;
        return gesture(s,r.centerX(),down?b:a,r.centerX(),down?a:b,310,false);
    }
    private static int axis(String raw,int start,int size){
        int value=Integer.parseInt(raw.trim());
        if(value<0||value>1000)throw new IllegalArgumentException();
        return start+Math.round(value*(size-1)/1000f);
    }
    private static boolean position(DiveService s,Rect display,String key){
        String[] args=key.substring(3).split("[,，]",-1);
        boolean swipe=key.startsWith("滑动@");
        if(swipe?(args.length!=4&&args.length!=5):args.length!=2)return false;
        int x=axis(args[0],display.left,display.width()),y=axis(args[1],display.top,display.height());
        int x2=swipe?axis(args[2],display.left,display.width()):x;
        int y2=swipe?axis(args[3],display.top,display.height()):y;
        int ms=swipe?(args.length==5?Integer.parseInt(args[4].trim()):320):
                key.startsWith("长按@")?Math.max(750,android.view.ViewConfiguration.getLongPressTimeout()+100):62;
        if(ms<1||ms>GestureDescription.getMaxGestureDuration())return false;
        return gesture(s,x,y,x2,y2,ms,key.startsWith("双击@"));
    }
    private static boolean gesture(DiveService s,int x,int y,int x2,int y2,int ms,boolean twice){
        Path path=new Path();path.moveTo(x,y);
        if(x!=x2||y!=y2)path.lineTo(x2,y2);
        GestureDescription.Builder gesture=new GestureDescription.Builder()
                .addStroke(new GestureDescription.StrokeDescription(path,0,ms));
        if(twice)gesture.addStroke(new GestureDescription.StrokeDescription(path,ms+80,ms));
        return s.dispatchGesture(gesture.build(),null,null);
    }
}
