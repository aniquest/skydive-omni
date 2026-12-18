package studio.dive;

import android.accessibilityservice.AccessibilityService;
import android.content.Intent;
import android.graphics.PixelFormat;
import android.view.*;
import android.view.accessibility.AccessibilityEvent;
import android.widget.*;
import static android.view.WindowManager.LayoutParams.*;
import static studio.dive.Kit.*;

/** Routes accessibility events only for the current user-authorized WebRTC share. */
public final class DiveService extends AccessibilityService {
    interface ActiveSession {
        boolean outsideTouch();
        boolean submit(String text);
        void editing(boolean open);
        void event(AccessibilityEvent event);
        void stop(String reason);
    }

    static DiveService live;
    private ActiveSession active;
    private WindowManager windows;
    private LiveBar strip;

    @Override protected void onServiceConnected() {
        super.onServiceConnected();
        windows = getSystemService(WindowManager.class);
        live = this;
    }

    @Override public void onAccessibilityEvent(AccessibilityEvent event) {
        if (active != null && event != null) active.event(event);
    }

    void enterOmni(ActiveSession session, boolean ignored) {
        if (live != this || active != null || session == null) throw new IllegalStateException();
        active = session;
        android.util.DisplayMetrics metrics = getResources().getDisplayMetrics();
        int width = Math.min(metrics.widthPixels - dp(this, 24), dp(this, 320));
        WindowManager.LayoutParams p = new WindowManager.LayoutParams(width, WRAP_CONTENT,
                TYPE_ACCESSIBILITY_OVERLAY, FLAG_NOT_FOCUSABLE | FLAG_NOT_TOUCH_MODAL |
                FLAG_WATCH_OUTSIDE_TOUCH, PixelFormat.TRANSLUCENT);
        p.gravity = Gravity.TOP | Gravity.LEFT;
        p.x = (metrics.widthPixels - width) / 2;
        p.y = dp(this, 6);
        strip = new LiveBar(this, this::dismiss, () -> {
            if (active == session) session.outsideTouch();
        });
        strip.setComposer(session::submit, session::editing);
        strip.drag = (dx, dy) -> {
            if (active != session || strip == null) return;
            android.util.DisplayMetrics d = getResources().getDisplayMetrics();
            p.x = Math.max(0, Math.min(d.widthPixels - strip.getWidth(), p.x + dx));
            p.y = Math.max(0, Math.min(d.heightPixels - strip.getHeight(), p.y + dy));
            try { windows.updateViewLayout(strip, p); }
            catch (RuntimeException ex) { dismiss(); }
        };
        windows.addView(strip, p);
    }

    void omniState(ActiveSession session, String title, String detail) {
        if (active == session && strip != null) strip.update(title, detail);
    }

    void omniCaption(ActiveSession session, String text) {
        if (active == session && strip != null) strip.caption(text);
    }

    void leaveOmni(ActiveSession session, String reason) {
        if (active != session) return;
        active = null;
        if (strip != null) {
            try { windows.removeView(strip); } catch (IllegalArgumentException ignored) {}
            strip = null;
        }
        if (reason != null && !reason.isEmpty()) Toast.makeText(this, reason, Toast.LENGTH_SHORT).show();
    }

    boolean sharing() { return active != null; }

    void dismiss() {
        ActiveSession session = active;
        if (session == null) return;
        try { session.stop("已停止共享"); }
        finally { if (active == session) leaveOmni(session, null); }
    }

    @Override public void onInterrupt() { dismiss(); }
    @Override public boolean onUnbind(Intent intent) {
        if (live == this) live = null;
        dismiss();
        return super.onUnbind(intent);
    }
    @Override public void onDestroy() {
        if (live == this) live = null;
        dismiss();
        super.onDestroy();
    }
}
