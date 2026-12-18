package studio.dive;

import android.app.Activity;
import android.content.Intent;
import android.graphics.*;
import android.os.*;
import android.util.Log;
import android.view.*;
import android.widget.*;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import static studio.dive.Kit.*;

/** A visual closed-loop benchmark. Neither screen capture nor a microphone is needed. */
public final class TargetActivity extends Activity implements RtcSession.Listener {
    private static final int SIDE = 448, EDGE = 81, STRIP = SIDE / 16, DURATION = 60_000;
    private static final String TAG = "DiveRTC";
    private static final Pattern TAP = Pattern.compile("TAP:坐标@([0-9]{1,4}),([0-9]{1,4})");
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ArrayList<Long> intervals = new ArrayList<>();
    private final SecureRandom random = new SecureRandom();
    private RtcSession rtc;
    private Board board;
    private TextView clock, status, control, hits, misses, stale, mean, p50, p95;
    private ProgressBar progress;
    private long start, shown, lastHit, total;
    private int revision, missCount, staleCount, video;
    private boolean pending;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        if (Build.VERSION.SDK_INT >= 30) getWindow().setDecorFitsSystemWindows(false);
        if (Build.VERSION.SDK_INT >= 29) getWindow().setNavigationBarContrastEnforced(false);
        LinearLayout root = stack(this, true);
        root.setBackgroundColor(WHITE);
        root.setOnApplyWindowInsetsListener((v, i) -> {
            int x = dp(this, 20);
            v.setPadding(x + i.getSystemWindowInsetLeft(), i.getSystemWindowInsetTop(),
                    x + i.getSystemWindowInsetRight(), dp(this, 14) + i.getSystemWindowInsetBottom());
            return i;
        });
        LinearLayout nav = stack(this, false);
        add(nav, button(this, "close", "返回", INK, this::finish), 44, 44, 0);
        add(nav, label(this, "随机方块", 21, INK, true), 0, -2, 1);
        clock = label(this, "", 21, BLUE, true);
        add(nav, clock, -2, -2, 0);
        add(root, nav, -1, 56, 0);
        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setMax(DURATION);
        add(root, progress, -1, 8, 0);
        gap(root, 10);
        add(root, label(this, "云端定位蓝块 · 仅发送画板与静音\n蓝块边长约为画板的 18%，每次命中后随机换位。", 13, GREY, false), -1, -2, 0);
        gap(root, 14);
        FrameLayout stage = new FrameLayout(this);
        stage.setBackground(shape(this, SOFT, 18));
        pad(stage, 10, 10);
        board = new Board();
        place(stage, board, -2, -2, Gravity.CENTER, 0, 0);
        add(root, stage, -1, 0, 1);
        gap(root, 14);
        LinearLayout scores = stack(this, false);
        hits = metric(scores, "命中", BLUE);
        misses = metric(scores, "失误", INK);
        stale = metric(scores, "过期", INK);
        add(root, scores, -1, -2, 0);
        gap(root, 12);
        LinearLayout latencies = stack(this, false);
        mean = metric(latencies, "平均间隔", INK);
        p50 = metric(latencies, "P50", INK);
        p95 = metric(latencies, "P95", INK);
        add(root, latencies, -1, -2, 0);
        status = label(this, "间隔以毫秒计，首个命中从蓝块出现时算起", 13, GREY, false);
        status.setGravity(Gravity.CENTER);
        add(root, status, -1, 54, 0);
        control = label(this, "", 17, WHITE, true);
        control.setGravity(Gravity.CENTER);
        hit(control, INK, 28, this::toggle);
        add(root, control, -1, 54, 0);
        setContentView(root);
        updateClock(0);
        updateScores();
    }

    private TextView metric(LinearLayout row, String name, int color) {
        LinearLayout column = stack(this, true);
        TextView number = label(this, "", 22, color, true);
        TextView caption = label(this, name, 13, GREY, false);
        number.setGravity(Gravity.CENTER);
        caption.setGravity(Gravity.CENTER);
        add(column, number, -1, -2, 0);
        gap(column, 3);
        add(column, caption, -1, -2, 0);
        add(row, column, 0, -2, 1);
        return number;
    }

    @Override protected void onResume() {
        super.onResume();
        RtcConfig c = RtcVault.restore(this);
        control.setText(c == null || !c.canShare() ? "配对云端模型" : "开始 60 秒测试");
    }
    @Override protected void onPause() {
        end("离开测试页，已中止");
        super.onPause();
    }

    private void toggle() {
        if (rtc != null) { end("已手动停止"); return; }
        RtcConfig config = RtcVault.restore(this);
        if (config == null || !config.canShare()) {
            startActivity(new Intent(this, RtcActivity.class).putExtra("pair", true));
            return;
        }
        pending = false;
        start = shown = lastHit = total = 0;
        revision = missCount = staleCount = video = 0;
        intervals.clear();
        board.clear();
        updateScores();
        updateClock(0);
        board.setKeepScreenOn(true);
        status.setText(config.label() + " · 正在连接");
        control.setText("停止测试");
        rtc = new RtcSession(this, config, this);
        rtc.start("target", false, null, SIDE, SIDE + STRIP);
    }

    private static long now() { return SystemClock.elapsedRealtime(); }

    @Override public void status(String info) { if (rtc != null && start == 0) status.setText(info); }
    @Override public void error(String message) { end(message); }
    @Override public void ready(int step) {
        if (rtc == null) return;
        status.setText("等待云端点击 · 命中间隔单位为毫秒");
        board.next();
    }

    // Timestamp the first actual draw, excluding pairing, setup, and time awaiting ready.
    private void appeared() {
        pending = false;
        shown = now();
        if (start == 0) {
            start = lastHit = shown;
            ui.post(this::tick);
        }
        Log.i(TAG, "target shown rev=" + revision + " offset_ms=" + (shown-start)
                + " center_px=" + board.square.exactCenterX() + "," + board.square.exactCenterY());
        ui.removeCallbacks(pushFrame);
        ui.post(pushFrame);
    }

    private final Runnable pushFrame = new Runnable() {
        public void run() {
            if (rtc == null || pending || now()-start >= DURATION) return;
            rtc.frame(board.wire);
            ui.postDelayed(this, 66);
        }
    };

    private void tick() {
        if (rtc == null) return;
        long elapsed = now()-start;
        if (elapsed >= DURATION) { end("60 秒测试完成"); return; }
        updateClock(elapsed);
        ui.postDelayed(this::tick, Math.min(100, DURATION-elapsed));
    }

    private void updateClock(long elapsed) {
        progress.setProgress((int) elapsed);
        clock.setText(String.format(Locale.US, "%.1f 秒", (DURATION-elapsed)/1000.0));
    }

    @Override public void action(int seq, int rev, String action, long age, int compute, int v, int audio) {
        if (rtc == null) return;
        video = v;
        if ("WAIT".equals(action)) return;
        long at = now();
        if ("STOP".equals(action) || (start != 0 && at-start >= DURATION)) {
            rtc.ack(seq, rev, false);
            end("模型已停止");
            return;
        }
        boolean applied = false;
        String outcome;
        Matcher point = TAP.matcher(action);
        if (start == 0 || pending || rev != revision || age < 0 || age > RtcSession.MAX_AGE_MS) {
            staleCount++;
            outcome = "stale";
        } else if (point.matches() && board.tap(Integer.parseInt(point.group(1)), Integer.parseInt(point.group(2)))) {
            applied = true;
            outcome = "hit";
            intervals.add(at-lastHit);
            total += at-lastHit;
            lastHit = at;
        } else {
            missCount++;
            outcome = "miss";
        }
        Log.i(TAG, "target " + outcome + " seq=" + seq + " rev=" + rev + " action=" + action
                + " offset_ms=" + (at-start) + " shown_ms=" + (at-shown) + " age_ms=" + age
                + " compute_ms=" + compute + " video=" + v);
        rtc.ack(seq, rev, applied);
        if (rtc == null) return;
        if (applied) board.next();
        updateScores();
        status.setText("已接收 " + v + " 帧 · 命中间隔单位为毫秒");
    }

    private void updateScores() {
        int n = intervals.size();
        hits.setText(String.valueOf(n));
        misses.setText(String.valueOf(missCount));
        stale.setText(String.valueOf(staleCount));
        ArrayList<Long> sorted = new ArrayList<>(intervals);
        Collections.sort(sorted);
        mean.setText(n == 0 ? "—" : String.valueOf(Math.round((double) total/n)));
        p50.setText(n == 0 ? "—" : String.valueOf(Math.round((sorted.get((n-1)/2) + sorted.get(n/2))/2.0)));
        p95.setText(n == 0 ? "—" : String.valueOf(sorted.get((int) Math.ceil(n*.95)-1)));
    }

    private void end(String reason) {
        if (rtc == null) return;
        long elapsed = start == 0 ? 0 : Math.min(DURATION, now()-start);
        boolean complete = elapsed == DURATION;
        RtcSession old = rtc;
        rtc = null;
        ui.removeCallbacksAndMessages(null);
        board.setKeepScreenOn(false);
        pending = false;
        updateClock(elapsed);
        updateScores();
        control.setText("再测一次");
        status.setText((complete ? "60 秒测试完成" : reason) + " · 间隔单位为毫秒");
        Log.i(TAG, "target finished complete=" + complete + " elapsed_ms=" + elapsed
                + " hits=" + intervals.size() + " misses=" + missCount + " stale=" + staleCount
                + " mean_ms=" + mean.getText() + " p50_ms=" + p50.getText() + " p95_ms=" + p95.getText()
                + " video=" + video);
        old.close();
    }

    private final class Board extends View {
        final Rect square = new Rect();
        final Bitmap wire = Bitmap.createBitmap(SIDE, SIDE+STRIP, Bitmap.Config.ARGB_8888);
        private final Canvas pixels = new Canvas(wire);
        private final Paint paint = new Paint();
        private final Paint hint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Rect region = new Rect(0, STRIP, SIDE, SIDE+STRIP);
        private final Rect bounds = new Rect();
        private boolean injecting, landed;
        private float x, y;
        private long touched;

        Board() {
            super(TargetActivity.this);
            hint.setColor(GREY);
            hint.setTextSize(dp(getContext(), 15));
            hint.setTextAlign(Paint.Align.CENTER);
            clear();
        }
        void clear() {
            square.setEmpty();
            touched = 0;
            pixels.drawColor(WHITE);
            invalidate();
        }
        @Override protected void onMeasure(int w, int h) {
            int side = Math.min(MeasureSpec.getSize(w), MeasureSpec.getSize(h));
            setMeasuredDimension(side, side);
            bounds.set(0, 0, side, side);
        }

        void next() {
            Rect candidate = new Rect();
            do {
                int left = random.nextInt(SIDE-EDGE+1), top = random.nextInt(SIDE-EDGE+1);
                candidate.set(left, top, left+EDGE, top+EDGE);
            } while (!square.isEmpty() && Rect.intersects(square, candidate));
            square.set(candidate);
            pending = true;
            revision++;
            pixels.drawColor(WHITE);
            paint.setStyle(Paint.Style.FILL);
            paint.setColor(0xff0000ff);
            pixels.drawRect(square.left, square.top+STRIP, square.right, square.bottom+STRIP, paint);
            // Frame identity only, MSB first. The receiver crops this strip before inference.
            paint.setColor(Color.BLACK);
            for (int i = 0; i < 16; i++)
                if ((revision & (0x8000 >>> i)) == 0)
                    pixels.drawRect(i*STRIP, 0, (i+1)*STRIP, STRIP, paint);
            rtc.revision(revision);
            invalidate();
        }

        @Override protected void onDraw(Canvas c) {
            c.drawBitmap(wire, region, bounds, null);
            if (square.isEmpty()) {
                c.drawText("云端就绪、蓝块出现后开始计时", getWidth()/2f, getHeight()/2f, hint);
                return;
            }
            if (pending && rtc != null) appeared();
            // Local touch feedback is never present in the transmitted bitmap.
            long age = now()-touched;
            if (touched > 0 && age < 360) {
                paint.setStyle(Paint.Style.STROKE);
                paint.setColor(landed ? 0xff009869 : 0xffdc4034);
                paint.setAlpha((int) (255*(360-age)/360));
                paint.setStrokeWidth(dp(getContext(), 3));
                c.drawCircle(x, y, dp(getContext(), 9+age/22f), paint);
                postInvalidateOnAnimation();
            }
        }

        boolean tap(int nx, int ny) {
            if (nx > 1000 || ny > 1000 || getWidth() == 0) return false;
            long time = SystemClock.uptimeMillis();
            float px = Math.min(getWidth()-1f, nx*getWidth()/1000f);
            float py = Math.min(getHeight()-1f, ny*getHeight()/1000f);
            MotionEvent down = MotionEvent.obtain(time, time, MotionEvent.ACTION_DOWN, px, py, 0);
            MotionEvent up = MotionEvent.obtain(time, time, MotionEvent.ACTION_UP, px, py, 0);
            injecting = true;
            landed = false;
            try {
                return dispatchTouchEvent(down) && dispatchTouchEvent(up) && landed;
            } finally {
                injecting = false;
                down.recycle();
                up.recycle();
            }
        }
        @Override public boolean onTouchEvent(MotionEvent event) {
            if (!injecting) return false;
            if (event.getActionMasked() == MotionEvent.ACTION_UP) {
                x = event.getX();
                y = event.getY();
                landed = square.contains((int)(x*SIDE/getWidth()), (int)(y*SIDE/getHeight()));
                touched = now();
                invalidate();
            }
            return true;
        }
    }
}
