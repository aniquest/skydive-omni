package studio.dive;

import android.content.Context;
import android.text.TextUtils;
import android.view.*;
import android.widget.*;
import static studio.dive.Kit.*;

/** Compact WebRTC overlay. Only the pill stops capture. A tap on the note hides it. */
final class LiveBar extends FrameLayout {
    private final TextView title, note;
    private final LinearLayout pill;
    private final Orb orb;
    private final Runnable fade = () -> hideNote();
    private final Runnable settle = () -> settleOrb();
    private final Runnable outside;
    private final int slop;
    private float downX, downY;
    private boolean dragging;
    interface Move { void by(int dx, int dy); }
    interface Submit { boolean submit(String text); }
    interface Editing { void changed(boolean open); }
    Move drag;
    private View tool;
    private CommandEditor editor;

    LiveBar(Context c, Runnable stop, Runnable outside) {
        super(c);
        this.outside = outside;
        slop = ViewConfiguration.get(c).getScaledTouchSlop();
        setMinimumHeight(dp(c, 60));
        pill = stack(c, false);
        hit(pill, 0xff101217, 32, stop);
        pill.setElevation(dp(c, 5));
        pad(pill, 3, 0);
        gap(pill, 6);
        orb = new Orb(c);
        add(pill, orb, 31, 31, 0);
        gap(pill, 8);
        title = label(c, "连接中", 15, WHITE, true);
        title.setSingleLine();
        title.setEllipsize(TextUtils.TruncateAt.END);
        add(pill, title, 0, -1, 1);
        tool = new Glyph(c, "volume", WHITE, 19);
        add(pill, tool, 26, -1, 0);
        gap(pill, 5);
        View line = new View(c);
        line.setBackgroundColor(0x44ffffff);
        add(pill, line, 1, 17, 0);
        gap(pill, 2);
        add(pill, button(c, "stop", "停止共享", WHITE, stop), 39, -1, 0);
        add(pill, button(c, "close", "结束会话", 0xffc2c8d2, stop), 37, -1, 0);
        place(this, pill, -1, 48, Gravity.TOP, 6, 6);
        ((LayoutParams)pill.getLayoutParams()).rightMargin = dp(c, 6);
        note = label(c, "", 14, WHITE, false);
        note.setMaxLines(3);
        note.setGravity(Gravity.CENTER);
        note.setEllipsize(TextUtils.TruncateAt.END);
        note.setBackground(shape(c, 0xf31b2027, 20));
        pad(note, 14, 11);
        note.setVisibility(GONE);
        note.setOnClickListener(v -> hideNote());
        place(this, note, -2, -2, Gravity.TOP | Gravity.CENTER_HORIZONTAL, 0, 60);
        pill.setContentDescription("正在连接，点按停止共享");
        animateOrb();
    }

    void setComposer(Submit send, Editing editing) {
        int index = pill.indexOfChild(tool);
        pill.removeViewAt(index);
        tool = CommandEditor.keyboard(getContext(), () -> compose(send, editing));
        pill.addView(tool, index, new LinearLayout.LayoutParams(dp(getContext(), 40), -1));
    }

    private void compose(Submit send, Editing editing) {
        if (editor != null) {
            editor.cancel();
            return;
        }
        if (!isAttachedToWindow()) return;
        hideNote();
        // Keep the stop button reachable even if the user moved the pill.
        int top = getLayoutParams() instanceof WindowManager.LayoutParams
                ? ((WindowManager.LayoutParams)getLayoutParams()).y : dp(getContext(), 6);
        int y = top < dp(getContext(), 64) ? top + dp(getContext(), 60) : dp(getContext(), 6);
        CommandEditor next = new CommandEditor(getContext(), y, send);
        editor = next;
        next.setOnDismissListener(d -> {
            if (editor != next) return;
            editor = null;
            editing.changed(false);
        });
        editing.changed(true);
        try {
            next.show();
        } catch (WindowManager.BadTokenException | WindowManager.InvalidDisplayException e) {
            editor = null;
            editing.changed(false);
            update("无法输入", "请重新开启屏幕共享");
        }
    }

    @Override public boolean dispatchTouchEvent(MotionEvent e) {
        if (e.getActionMasked() == MotionEvent.ACTION_OUTSIDE) {
            if (editor == null) outside.run();
            return false;
        }
        if (drag != null) {
            switch (e.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    downX = e.getRawX(); downY = e.getRawY(); dragging = false;
                    break;
                case MotionEvent.ACTION_MOVE:
                    float dx = e.getRawX() - downX, dy = e.getRawY() - downY;
                    if (!dragging && Math.hypot(dx, dy) <= slop) break;
                    if (!dragging) {
                        MotionEvent cancel = MotionEvent.obtain(e);
                        cancel.setAction(MotionEvent.ACTION_CANCEL);
                        super.dispatchTouchEvent(cancel);
                        cancel.recycle();
                        dragging = true;
                    }
                    drag.by(Math.round(dx), Math.round(dy));
                    downX = e.getRawX(); downY = e.getRawY();
                    return true;
                case MotionEvent.ACTION_CANCEL:
                case MotionEvent.ACTION_UP:
                    if (dragging) { dragging = false; return true; }
            }
        }
        return super.dispatchTouchEvent(e);
    }

    // Leave static apps static between status changes, so the GPU can reuse
    // their vision embeddings. Do not animate on each audio chunk.
    private void animateOrb() {
        orb.still = false;
        orb.invalidate();
        removeCallbacks(settle);
        postDelayed(settle, 1100);
    }

    private void settleOrb() { orb.still = true; }
    private void hideNote() { note.setVisibility(GONE); }

    void caption(String text) {
        if (text == null || text.isEmpty()) return;
        if (!text.contentEquals(note.getText())) note.setText(text);
        if (!note.isShown()) note.setVisibility(VISIBLE);
        removeCallbacks(fade);
        postDelayed(fade, 6000);
    }

    void update(String name, String message) {
        boolean changed = !name.contentEquals(title.getText());
        if (changed) title.setText(name);
        pill.setContentDescription(name + "，点按停止共享");
        if (message == null || message.isEmpty()) return;
        if (message.contentEquals(note.getText()) && !changed && note.isShown()) return;
        note.setText(message);
        note.setVisibility(VISIBLE);
        removeCallbacks(fade);
        postDelayed(fade, 1650);
        animateOrb();
    }

    @Override protected void onDetachedFromWindow() {
        if (editor != null) editor.dismiss();
        removeCallbacks(fade);
        removeCallbacks(settle);
        super.onDetachedFromWindow();
    }
}
