package studio.dive;

import android.graphics.Rect;
import android.text.InputType;
import android.view.accessibility.AccessibilityNodeInfo;
import java.util.*;
import java.util.regex.Pattern;

/** The current foreground tree stays on the phone and is replaced on each check. */
final class Scene {
    private static final Pattern SPACE=Pattern.compile("[\\p{Cntrl}\\p{Z}]+");
    static String plain(CharSequence value){
        return value==null?"":SPACE.matcher(value).replaceAll(" ").trim();
    }
    static String compact(CharSequence value){
        return plain(value).replace(" ","").toLowerCase(Locale.ROOT);
    }
    static boolean password(AccessibilityNodeInfo n){
        if(n.isPassword())return true;
        int t=n.getInputType();
        int kind=t&InputType.TYPE_MASK_CLASS,v=t&InputType.TYPE_MASK_VARIATION;
        if(kind==InputType.TYPE_CLASS_NUMBER&&v==InputType.TYPE_NUMBER_VARIATION_PASSWORD)return true;
        return kind==InputType.TYPE_CLASS_TEXT&&(v==InputType.TYPE_TEXT_VARIATION_PASSWORD||
                v==InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD||v==InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD);
    }
    final int window;
    final String pkg;
    final Rect bounds;
    private final AccessibilityNodeInfo rootNode;
    boolean sensitive;
    final List<Item> items=new ArrayList<>();
    static final class Item {
        final AccessibilityNodeInfo node,button;
        final Rect rect;
        final String text,desc,hint;
        final boolean focused,enabled,edit,scroll;
        Item(AccessibilityNodeInfo n,AccessibilityNodeInfo b,Rect r){
            node=n;button=b;rect=r;
            text=plain(n.getText());desc=plain(n.getContentDescription());hint=plain(n.getHintText());
            focused=n.isFocused();enabled=n.isEnabled();edit=n.isEditable();scroll=n.isScrollable();
        }
        boolean same(Item o){
            return node.equals(o.node)&&Objects.equals(button,o.button)&&rect.equals(o.rect)&&
                    focused==o.focused&&enabled==o.enabled&&edit==o.edit&&scroll==o.scroll&&
                    text.equals(o.text)&&desc.equals(o.desc)&&hint.equals(o.hint);
        }
        int score(String key){
            if(!enabled)return 0;
            String ck=compact(key);
            int rank=0;
            for(String label:new String[]{text,desc,hint}){
                String cl=compact(label);
                if(label.equalsIgnoreCase(key))rank=100;
                else if(!ck.isEmpty()&&cl.equals(ck))rank=Math.max(rank,98);
                else if(button!=null&&button.isClickable()&&KeyLabels.rank(key,label)>0)
                    rank=Math.max(rank,95);
                else if(label.toLowerCase(Locale.ROOT).contains(key.toLowerCase(Locale.ROOT)))
                    rank=Math.max(rank,70-Math.min(35,label.length()-key.length()));
                else if(!ck.isEmpty()&&cl.contains(ck))
                    rank=Math.max(rank,72-Math.min(35,cl.length()-ck.length()));
            }
            return rank==0?0:rank+(button!=null?6:0)+(focused?3:0);
        }
        int keyRank(String key){
            if(!enabled||button==null||!button.isEnabled()||!button.isVisibleToUser()||
                    !button.isClickable()||button.isEditable())return 0;
            int rank=Math.max(KeyLabels.rank(key,text),KeyLabels.rank(key,desc));
            return rank==0?0:2*rank+(node.equals(button)?1:0);
        }
    }
    private static final class Entry {
        final AccessibilityNodeInfo node,ancestor;
        Entry(AccessibilityNodeInfo n,AccessibilityNodeInfo a){node=n;ancestor=a;}
    }
    Scene(int id,Rect area){window=id;pkg="";bounds=area;rootNode=null;}
    Scene(AccessibilityNodeInfo root,Rect area,boolean inspectOnly){
        rootNode=root;
        window=root.getWindowId();pkg=plain(root.getPackageName());bounds=area;
        ArrayDeque<Entry> queue=new ArrayDeque<>();
        HashSet<AccessibilityNodeInfo> seen=new HashSet<>();
        queue.add(new Entry(root,null));
        while(!queue.isEmpty()){
            Entry e=queue.removeFirst();
            AccessibilityNodeInfo n=e.node;
            if(!seen.add(n))continue;
            if(n.isVisibleToUser()&&password(n)){sensitive=true;return;}
            AccessibilityNodeInfo b=n.isClickable()||n.isEditable()?n:e.ancestor;
            if(!inspectOnly&&n.isVisibleToUser()){
                Rect r=new Rect();n.getBoundsInScreen(r);
                if(r.intersect(bounds)&&!r.isEmpty()&&(n.isClickable()||n.isEditable()||n.isScrollable()||
                        n.getText()!=null||n.getContentDescription()!=null||n.getHintText()!=null))
                    items.add(new Item(n,b,r));
            }
            for(int i=0;i<n.getChildCount();i++){
                AccessibilityNodeInfo child=n.getChild(i);
                if(child!=null)queue.addLast(new Entry(child,b));
            }
        }
    }
    boolean same(Scene other){
        if(other==null||window!=other.window||!pkg.equals(other.pkg)||!bounds.equals(other.bounds)||
                items.size()!=other.items.size())return false;
        for(int i=0;i<items.size();i++)if(!items.get(i).same(other.items.get(i)))return false;
        return true;
    }
    Item match(String query){
        String key=plain(query);
        if(key.isEmpty())return null;
        int best=0;Item picked=null;
        for(Item item:items){
            int rank=item.score(key);
            if(rank>best){picked=item;best=rank;}
        }
        return picked;
    }
    // A group never uses substring matches, editable fields or coordinate taps.
    Item keyButton(String key){
        int best=0;
        Item picked=null;
        boolean ambiguous=false;
        for(Item item:items){
            int rank=item.keyRank(key);
            if(rank>best){best=rank;picked=item;ambiguous=false;}
            else if(rank>0&&rank==best&&!item.button.equals(picked.button))ambiguous=true;
        }
        return ambiguous?null:picked;
    }
    boolean keyCurrent(AccessibilityNodeInfo root,Item item,String key){
        if(root==null||!root.equals(rootNode)||root.getWindowId()!=window||
                !pkg.equals(plain(root.getPackageName()))||!current(item.node))return false;
        if(item.button!=item.node&&!current(item.button))return false;
        Rect r=new Rect();
        item.node.getBoundsInScreen(r);
        if(!r.intersect(bounds)||!r.equals(item.rect))return false;
        Item fresh=new Item(item.node,item.button,r);
        return fresh.keyRank(key)>0;
    }
    boolean current(AccessibilityNodeInfo node){
        return node!=null&&node.refresh()&&node.getWindowId()==window&&node.isVisibleToUser()
                &&node.isEnabled()&&!password(node);
    }
}
