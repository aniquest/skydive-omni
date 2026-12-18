package studio.dive;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.Consumer;

/**
 * One transport per process. The main looper owns all state transitions. A cold
 * session and an in-flight standby use the same path, so claiming an offer cannot
 * submit a second one and evict the first connection on the single-peer backend.
 */
final class RtcStandby implements RtcPeer.Listener {
    private static final String TAG = "DiveRTC";
    private static final long IDLE_MS = 90_000, FORWARD_REUSE_MS = 65_000;
    private static final ExecutorService SIGNALING =
            Executors.newSingleThreadExecutor(r -> new Thread(r, "Dive-Signaling"));
    private static RtcStandby current;

    private final Context app;
    private final RtcConfig config;
    private final Handler main = new Handler(Looper.getMainLooper());
    private RtcPeer peer;
    private RtcSession session;
    private Consumer<String> report;
    private volatile boolean closed;
    private boolean retried, open, routeConfirmed;
    private long offeredAt, openedAt;
    private String status = "正在连接";

    private RtcStandby(Context context, RtcConfig config) {
        this.app = context.getApplicationContext();
        this.config = config;
        main.post(this::dial);
        main.postDelayed(() -> error("连接超时，请检查网络"), 90_000);
    }

    private static long now() { return SystemClock.elapsedRealtime(); }

    static boolean connected() {
        return current != null && current.open && !current.closed &&
                (busy() || !current.expired());
    }

    static boolean busy() { return current != null && current.session != null; }

    static boolean verified(RtcConfig config) {
        return connected() && current.routeConfirmed && current.config.samePairing(config);
    }

    private boolean expired() {
        return config.expired() || (open && now() - openedAt >= IDLE_MS);
    }

    static void connect(Context context, RtcConfig config, Consumer<String> report) {
        if (busy()) {
            if (report != null) report.accept(current.open ? "已连接 · 会话使用中" : "会话连接中");
            return;
        }
        if (config == null || config.expired()) {
            release();
            if (report != null) report.accept(config == null ? "请先配对" : "配对已过期");
            return;
        }
        if (current != null && (!current.config.samePairing(config) || current.expired())) release();
        if (current == null) current = new RtcStandby(context, config);
        current.report = report;
        if (report != null) report.accept(current.status);
    }

    /** Drop only the idle path. Activity lifecycle events never close a live service. */
    static void release() {
        if (current != null && !busy()) current.dispose();
    }

    // Install ownership before sending any callbacks. The caller stores the
    // returned transport before calling activate(), including the warm path.
    static RtcStandby claim(Context context, RtcConfig config, RtcSession session) {
        if (busy()) return null;
        if (current != null && (!current.config.samePairing(config) || current.expired() ||
                (config.forwarded() && current.offeredAt != 0 &&
                        now() - current.offeredAt > FORWARD_REUSE_MS))) release();
        if (current == null) current = new RtcStandby(context, config);
        current.report = null;
        current.session = session;
        if (current.open) current.main.removeCallbacksAndMessages(null);
        return current;
    }

    void activate() {
        if (open) {
            Log.i(TAG, "Reusing open channel idle_ms=" + (now() - openedAt));
            session.open(peer);
        } else status(status);
    }

    private void dial() {
        if (closed) return;
        if (config.expired()) { error("配对已过期"); return; }
        peer = new RtcPeer(app, this);
        peer.start(("c".equals(config.kind) || config.directGpu()) ? "stun:stun.l.google.com:19302" : "");
    }

    private void status(String value) {
        status = value;
        if (session != null) session.status(config.label() + " · " + value);
        else if (report != null) report.accept(value);
    }

    @Override public void offer(String sdp) {
        if (closed) return;
        offeredAt = now();
        status("正在验证连接");
        SIGNALING.execute(() -> {
            if (closed) return;
            try {
                String answer = config.exchange(sdp);
                main.post(() -> {
                    if (closed) return;
                    peer.answer(answer);
                    status("正在建立加密通道");
                });
            } catch (RtcConfig.RouteError e) {
                main.post(() -> error(e.getMessage()));
            } catch (Exception e) {
                Log.w(TAG, "Signaling failed: " + e.getClass().getSimpleName());
                main.post(() -> error(config.forwarded() ? "转发失败，请检查 Mac 与 Colab" : "配对失败，请检查网络"));
            }
        });
    }

    @Override public void selectedRoute(boolean relayed) {
        if (closed) return;
        if (relayed != config.forwarded()) {
            error("实际网络路径与配对方式不符，连接已停止");
            return;
        }
        routeConfirmed = true;
        if (open && session == null) status("已连接");
    }

    @Override public void open() {
        if (closed || open) return;
        if (config.expired()) { error("配对已过期"); return; }
        main.removeCallbacksAndMessages(null);
        open = true;
        openedAt = now();
        if (session != null) { session.open(peer); return; }
        main.postDelayed(() -> {
            if (!closed && session == null) {
                Consumer<String> update = report;
                dispose();
                if (update != null) update.accept(config.expired() ? "配对已过期" : "待机已结束");
            }
        }, Math.min(IDLE_MS, Math.max(1, config.expiresAt - System.currentTimeMillis())));
        // Keep the paired forwarding path active while all media tracks are detached.
        if (config.forwarded()) main.postDelayed(this::keepAlive,1800);
        Log.i(TAG, "Standby open, no media attached");
        status("已连接");
    }

    private void keepAlive() {
        if(closed || session!=null || !open)return;
        if(!peer.send("{\"type\":\"idle\"}")) {error("待机已断开");return;}
        main.postDelayed(this::keepAlive,1800);
    }

    @Override public void message(String text) {
        if (closed) return;
        if (session == null || !open) { error("收到异常待机消息"); return; }
        session.message(text);
    }

    @Override public void error(String reason) {
        if (closed) return;
        if (!open && !config.forwarded() && config.canShare() && reason.startsWith("ICE 连接失败"))
            reason = "直连未通 · 请检查两端 UDP 网络";
        if (RtcPeer.NO_ADDRESS.equals(reason) && !retried && offeredAt == 0) {
            retried = true;
            peer.close();
            main.postDelayed(this::dial, 850);
            status("正在重试网络连接");
            return;
        }
        RtcSession owner = session;
        Consumer<String> update = report;
        dispose();
        if (owner != null) owner.error(reason);
        else if (update != null) update.accept(reason);
    }

    void dispose() {
        if (closed) return;
        closed = true;
        if (current == this) current = null;
        main.removeCallbacksAndMessages(null);
        session = null;
        report = null;
        if (peer != null) peer.close();
    }
}
