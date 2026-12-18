package studio.dive;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.graphics.Rect;
import android.os.*;
import android.view.accessibility.*;
import android.widget.Toast;

/** A user-confirmed, in-memory projection. Each action belongs to one verified foreground window and screen revision. */
@android.annotation.TargetApi(34)
public final class RtcShare extends Service implements RtcSession.Listener, DiveService.ActiveSession {
    private static final String CHANNEL = "rtc_projection";
    private static final String STOP = "studio.dive.RTC_STOP";
    private static final int ID = 5131;
    private static int nextId;
    private static Request pending;
    private static RtcShare active;

    private static final class Request {
        final RtcChooser activity;
        final RtcConfig config;
        final Intent grant;
        final String task;
        final boolean mic;
        final int id = ++nextId;
        Request(RtcChooser activity, RtcConfig config, Intent grant, String task, boolean mic) {
            this.activity = activity; this.config = config; this.grant = grant; this.task = task; this.mic = mic;
        }
    }

    static void choose(Activity a, RtcConfig config) {
        if (Build.VERSION.SDK_INT < 34) { toast(a, "屏幕共享需要 Android 14 或更高版本"); return; }
        if (!paired(config)) { toast(a, "请先配对云端模型"); return; }
        if (active != null || pending != null) { toast(a, "请先停止当前共享"); return; }
        if (DiveService.live != null) DiveService.live.dismiss();
        RtcChooser.begin(a, config);
    }

    private static boolean paired(RtcConfig c) {
        return c != null && c.canShare() && !c.expired() && c.samePairing(RtcConfig.active);
    }

    private static void toast(Context c, String text) { Toast.makeText(c, text, Toast.LENGTH_LONG).show(); }

    static void start(RtcChooser a, RtcConfig config, Intent grant, String task) {
        start(a, config, grant, task, false);
    }

    static void start(RtcChooser a, RtcConfig config, Intent grant, String task, boolean mic) {
        if (!paired(config) || grant == null) { a.abort("当前配对或共享授权已失效"); return; }
        if (active != null || pending != null || DiveService.live == null || a.isFinishing() ||
                !a.getWindow().getDecorView().isShown() || a.isDestroyed()) {
            a.abort("启动条件已变化，请重新开始"); return;
        }
        Request r = new Request(a, config, grant, task, mic);
        pending = r;
        try {
            if (a.startForegroundService(new Intent(a, RtcShare.class).putExtra("id", r.id)) == null)
                throw new IllegalStateException();
        } catch (RuntimeException e) {
            pending = null;
            a.abort("请在 Dive 前台启动共享并检查权限");
        }
    }

    private final Handler ui = new Handler(Looper.getMainLooper());
    private int id, revision = 1, lastSeq;
    private long launched, unverifiedSince, quietUntil;
    private Rect display;
    private String pkg, queued, lastCaption = "";
    private boolean composing;
    private long resumeAt;
    private boolean ended, ready, watching, registered, mic;
    private RtcConfig config;
    private Intent grant;
    private DiveService service;
    private RtcSession session;
    private Scene page;
    private final BroadcastReceiver screen = new BroadcastReceiver() {
        @Override public void onReceive(Context c, Intent i) { stop("锁屏已停止共享"); }
    };

    @Override public IBinder onBind(Intent i) { return null; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        int token = intent == null ? -1 : intent.getIntExtra("id", -1);
        if (intent != null && STOP.equals(intent.getAction())) {
            if (active == this && token == id) stop("已停止共享");
            else if (active == null && pending == null) stopSelf(startId);
            return START_NOT_STICKY;
        }
        Request r = pending;
        if (r == null || token != r.id || active != null) {
            if (active == null && pending == null) stopSelf(startId);
            return START_NOT_STICKY;
        }
        pending = null;
        active = this;
        id = r.id;
        try {
            Intent desktop = new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME);
            grant = r.grant;
            queued = r.task;
            mic = r.mic;
            config = r.config;
            service = DiveService.live;
            NotificationManager manager = getSystemService(NotificationManager.class);
            NotificationChannel channel = new NotificationChannel(CHANNEL, "实时屏幕共享", NotificationManager.IMPORTANCE_LOW);
            channel.setSound(null, null);
            manager.createNotificationChannel(channel);
            if (!manager.areNotificationsEnabled() || manager.getNotificationChannel(CHANNEL).getImportance()
                    == NotificationManager.IMPORTANCE_NONE) throw new IllegalStateException();
            if (service == null || r.activity.isFinishing() || r.activity.isDestroyed() ||
                !r.activity.getWindow().getDecorView().isShown() || !allowed()) throw new IllegalStateException();
            startForeground(ID, notice("正在连接 · 点按停止共享"),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
                    | (mic ? ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE : 0));
            registerReceiver(screen, new IntentFilter(Intent.ACTION_SCREEN_OFF), Context.RECEIVER_NOT_EXPORTED);
            registered = true;
            service.enterOmni(this, false);
            service.omniState(this, "连接中", "正在连接 WebRTC");
            launched = now();
            r.activity.startActivity(desktop.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            r.activity.finish();
            ui.postDelayed(this::watch, 250);
        } catch (RuntimeException e) {
            r.activity.abort("无法启动共享，请检查通知和无障碍权限");
            stop("无法启动共享");
        }
        return START_NOT_STICKY;
    }

    private Notification notice(String text) {
        Intent intent = new Intent(this, RtcShare.class).setAction(STOP).putExtra("id", id);
        PendingIntent stop = PendingIntent.getService(this, id, intent, PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, CHANNEL).setSmallIcon(R.drawable.logo)
            .setContentTitle(mic ? "Dive · 实时共享屏幕与麦克风" :
                config.forwarded() ? "Dive · 加密转发屏幕画面与文字" : "Dive · 直连共享屏幕画面与文字")
            .setContentText(text)
            .setContentIntent(stop).setDeleteIntent(stop).setOnlyAlertOnce(true).setOngoing(true)
            .setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
            .addAction(new Notification.Action.Builder(null, "停止共享", stop).build()).build();
    }

    private long now() { return SystemClock.elapsedRealtime(); }
    private boolean allowed() {
        return paired(config) && DiveService.live == service && service != null &&
            getSystemService(PowerManager.class).isInteractive() &&
            !getSystemService(KeyguardManager.class).isKeyguardLocked() &&
            (!mic || checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED;
    }

    private void invalidatePage() {
        if (page != null || pkg != null) {
            pkg = null;
            page = null;
            if (session != null) session.revision(++revision);
        }
        quietUntil = now() + 100;
        if (unverifiedSince == 0) unverifiedSince = now();
        if (now() - unverifiedSince > 5000) stop("无法确认前台窗口，已停止");
    }

    private void watch() {
        if (ended) return;
        recheck();
        if (ended) return;
        if (!watching && page != null) {
            watching = true;
            Rect bounds = getSystemService(android.view.WindowManager.class).getMaximumWindowMetrics().getBounds();
            float factor = Math.min(1f, 960f / Math.max(bounds.width(), bounds.height()));
            int width = Math.max(2, Math.round(bounds.width() * factor) & ~1);
            int height = Math.max(2, Math.round(bounds.height() * factor) & ~1);
            session = new RtcSession(this, config, this);
            session.start("screen", mic, grant, width, height);
            grant = null;
            if (!ended) session.revision(revision);
        } else if (!watching && !composing && now()>resumeAt && now()-launched>6500) { stop("未进入桌面，已停止"); return; }
        if (!ended) ui.postDelayed(this::watch, 260);
    }

    private void recheck() {
        if (ended) return;
        if (!allowed()) { stop("共享条件已改变，已停止"); return; }
        if (composing || now() < resumeAt) return;
        try {
            AccessibilityNodeInfo root = service.getRootInActiveWindow();
            AccessibilityWindowInfo win = root == null ? null : root.getWindow();
            java.util.List<AccessibilityWindowInfo> windows = service.getWindows();
            if (win == null) for (AccessibilityWindowInfo candidate : windows) {
                if (candidate.isActive()) { win = candidate; break; }
            }
            if (win == null || !win.isActive() || (root != null && root.getWindowId() != win.getId())) {
                invalidatePage(); return;
            }
            if (win.getType() == AccessibilityWindowInfo.TYPE_ACCESSIBILITY_OVERLAY ||
                    win.getType() == AccessibilityWindowInfo.TYPE_INPUT_METHOD) {
                invalidatePage(); return;
            }
            if (root == null) root = win.getRoot();
            String next = root == null ? "" : Scene.plain(root.getPackageName());
            if (!watching && next.equals(getPackageName())) return;
            Rect screen = getSystemService(android.view.WindowManager.class).getMaximumWindowMetrics().getBounds();
            Rect bounds = new Rect();
            win.getBoundsInScreen(bounds);
            if (!bounds.intersect(screen)) bounds.set(screen);
            Scene current = root == null ? new Scene(win.getId(), bounds) : new Scene(root, bounds, false);
            if (current.sensitive) { stop("发现密码输入框，已停止共享"); return; }
            for (AccessibilityWindowInfo other : windows) {
                if (other.getId() == win.getId() || other.getType() != AccessibilityWindowInfo.TYPE_APPLICATION) continue;
                AccessibilityNodeInfo extra = other.getRoot();
                if (extra != null && new Scene(extra,screen,true).sensitive) {
                    stop("发现密码输入框，已停止共享"); return;
                }
            }
            unverifiedSince = 0;
            boolean changed = !current.same(page) || !screen.equals(display);
            display = screen;
            page = current;
            pkg = next;
            if (changed && session != null) session.revision(++revision);
        } catch (RuntimeException e) { invalidatePage(); }
    }

    @Override public boolean submit(String text) {
        if (ended || !composing || text.trim().isEmpty() || text.length() > 500) return false;
        queued = text.trim();
        return true;
    }

    @Override public void editing(boolean open) {
        if (ended) return;
        composing = open;
        if (open) {
            queued = null;
            if (ready) session.instruction("");
        } else {
            // Ignore the keyboard and its exit animation. The new revision
            // ensures that subsequent actions use the uncovered app.
            resumeAt = now() + 220;
            if (!watching) launched = now();
            ui.postDelayed(this::dispatchTask, 225);
        }
    }

    private void dispatchTask() {
        if (ended || !ready || composing) return;
        recheck();
        if (ended) return;
        if (page == null || now() < resumeAt || now() < quietUntil) {
            ui.postDelayed(this::dispatchTask, 60);
            return;
        }
        if (queued == null || queued.isEmpty()) {
            if (mic) {
                session.revision(++revision);
                if (session.instruction("根据用户的实时语音指令操作手机屏幕"))
                    service.omniState(this, "聆听中", "实时语音控制已开启");
                return;
            }
            service.omniState(this, "待指令", "点键盘输入任务");
            return;
        }
        String text = queued;
        queued = null;
        session.revision(++revision);
        if (session.instruction(text)) service.omniState(this, "执行中", "");
    }

    @Override public boolean outsideTouch() {
        if (composing) return false;
        quietUntil = now()+120;
        if (!ended && session != null) session.revision(++revision);
        return false;
    }

    private final Runnable refresh = this::recheck;

    @Override public void event(AccessibilityEvent event) {
        if (ended || composing) return;
        if (event.isPassword()) { stop("发现密码输入框，已停止共享"); return; }
        int kind = event.getEventType();
        if (kind == AccessibilityEvent.TYPE_TOUCH_INTERACTION_START ||
                kind == AccessibilityEvent.TYPE_TOUCH_INTERACTION_END) { outsideTouch(); return; }
        if (!watching) return;
        if (kind == AccessibilityEvent.TYPE_WINDOWS_CHANGED || kind == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED ||
                kind == AccessibilityEvent.TYPE_VIEW_FOCUSED) {
            recheck();
        } else if (pkg != null && pkg.equals(Scene.plain(event.getPackageName())) && !ui.hasCallbacks(refresh)) {
            ui.postDelayed(refresh, 64);
        }
    }

    @Override public void status(String info) {
        if (!ended) service.omniState(this, "连接中", info);
    }
    @Override public void ready(int step) {
        recheck();
        if (ended) return;
        ready = true;
        ui.postDelayed(() -> stop("90 秒试用结束"), 90_000);
        dispatchTask();
        if (ended) return;
        getSystemService(NotificationManager.class).notify(ID, notice("共享中 · 点浮条或通知停止"));
    }

    @Override public void action(int seq, int rev, String action, long age, int compute, int video, int audio) {
        if (ended || !ready || composing || now() < resumeAt) return;
        if (session != null && !session.caption.isEmpty() && !session.caption.equals(lastCaption)) {
            lastCaption = session.caption;
            service.omniCaption(this, lastCaption);
        }
        if ("STOP".equals(action)) { stop("已停止共享"); return; }
        if ("WAIT".equals(action)) {
            if (session!=null) {
                String phase = session.phase;
                service.omniState(this, "decoding".equals(phase) ? "执行中" :
                    "observing".equals(phase) ? "观察中" : "待指令",
                    "unclear".equals(phase) ? "请换个说法或补充目标" : "");
            }
            return;
        }
        if (seq <= lastSeq || rev != revision || age < 0 || age > RtcSession.MAX_AGE_MS ||
                action == null || !action.startsWith("TAP:") || action.length() <= 4 ||
                action.codePointCount(4,action.length()) > 1000) return;
        lastSeq = seq;
        if (page == null || now() < quietUntil) return;
        long received = now();
        recheck();
        if (ended || page == null || rev != revision || now() < quietUntil ||
                age + now() - received > RtcSession.MAX_AGE_MS) return;
        try {
            boolean applied = OmniExternal.apply(service,page,display,action.substring(4));
            if (ended) return;
            android.util.Log.i("DiveRTC","screen seq="+seq+" applied="+applied+" tick_age_ms="+age);
            session.ack(seq,rev,applied);
            if (ended) return;
            if (applied) session.revision(++revision);
            if (!ended) service.omniState(this, applied ? "已执行" : "待指令", applied ? "" : "未找到目标");
        } catch (RuntimeException e) {
            if (!ended) service.omniState(this,"待指令","操作未完成");
        }
    }

    @Override public void error(String message) { stop(message); }

    @Override public void stop(String reason) {
        if (ended) return;
        android.util.Log.i("DiveRTC","screen stopped ready="+ready+" reason="+reason);
        ended = true;
        queued = null;
        lastCaption = "";
        if (active == this) active = null;
        ui.removeCallbacksAndMessages(null);
        if (session != null) session.close();
        session = null;
        page = null;
        grant = null;
        config = null;
        if (registered) { unregisterReceiver(screen); registered = false; }
        if (service != null) service.leaveOmni(this, reason);
        stopForeground(STOP_FOREGROUND_REMOVE);
        stopSelf();
    }
    @Override public void onDestroy() { stop("服务已断开，已停止共享"); super.onDestroy(); }
}
