package studio.dive;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.drawable.GradientDrawable;
import android.os.*;
import android.provider.Settings;
import android.view.*;
import android.widget.*;
import static studio.dive.Kit.*;

/** Standby opens only the WebRTC transport. Media is started by a separate, explicit flow. */
public final class MainActivity extends Activity {
    private TextView badge, route, detail, manage, access, hint, action;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Runnable connect = this::connectRtc;
    private boolean resumed;
    private int retries;
    private String status = "";
    private LiveBar preview;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        if (Build.VERSION.SDK_INT >= 30) getWindow().setDecorFitsSystemWindows(false);
        else getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LAYOUT_STABLE |
                View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
        if (Build.VERSION.SDK_INT >= 29) getWindow().setNavigationBarContrastEnforced(false);

        int width = getResources().getConfiguration().screenWidthDp;
        int height = getResources().getConfiguration().screenHeightDp;
        int margin = width < 375 ? 18 : 24;
        boolean compact = height < 740;
        LinearLayout root = stack(this, true);
        root.setBackgroundColor(WHITE);
        ScrollView scroll = new ScrollView(this);
        scroll.setVerticalScrollBarEnabled(false);
        scroll.setOverScrollMode(View.OVER_SCROLL_IF_CONTENT_SCROLLS);
        add(root, scroll, -1, 0, 1);
        LinearLayout page = stack(this, true);
        scroll.addView(page, -1, -2);

        FrameLayout sky = new FrameLayout(this);
        // Let the header text define the height, not the sky bitmap's intrinsic pixel size.
        ImageView image = new ImageView(this) {
            @Override protected void onMeasure(int widthSpec, int heightSpec) {
                setMeasuredDimension(MeasureSpec.getSize(widthSpec),
                        MeasureSpec.getMode(heightSpec) == MeasureSpec.EXACTLY ? MeasureSpec.getSize(heightSpec) : 0);
            }
        };
        image.setImageResource(R.drawable.sky);
        image.setScaleType(ImageView.ScaleType.CENTER_CROP);
        place(sky, image, -1, -1, 0, 0, 0);
        View shade = new View(this);
        shade.setBackground(new GradientDrawable(GradientDrawable.Orientation.BL_TR,
                new int[]{0xdc084190, 0x330561de, 0x17005ca7}));
        place(sky, shade, -1, -1, 0, 0, 0);
        LinearLayout header = stack(this, true);
        LinearLayout nav = stack(this, false);
        add(nav, new Glyph(this, "cursor", WHITE, 25), 25, 44, 0);
        gap(nav, 5);
        TextView logo = label(this, "Dive", 25, WHITE, true);
        logo.setLetterSpacing(-.04f);
        add(nav, logo, 0, -2, 1);
        badge = label(this, "WebRTC", 13, WHITE, true);
        hit(badge, 0x65213c82, 22, this::manageRtc);
        pad(badge, 14, 10);
        add(nav, badge, -2, -2, 0);
        add(header, nav, -1, -2, 0);
        gap(header, Math.min(150, Math.max(28, Math.round(height * .135f) - 52)));
        TextView title = label(this, "想让我做什么？", compact ? 28 : 32, WHITE, true);
        title.setShadowLayer(6, 0, 2, 0x44002b60);
        add(header, title, -1, -2, 0);
        gap(header, 10);
        TextView subtitle = label(this, "输入任务，和 Dive 一起看屏幕", 15, WHITE, false);
        subtitle.setShadowLayer(4, 0, 1, 0x66002b60);
        add(header, subtitle, -1, -2, 0);
        gap(header, 56);
        place(sky, header, -1, -2, Gravity.TOP, 0, 0);
        GradientDrawable curve = shape(this, WHITE, 0);
        int r = dp(this, 29);
        curve.setCornerRadii(new float[]{r,r,r,r,0,0,0,0});
        View edge = new View(this);
        edge.setBackground(curve);
        place(sky, edge, -1, 30, Gravity.BOTTOM, 0, 0);
        add(page, sky, -1, -2, 0);

        LinearLayout body = stack(this, true);
        add(page, body, -1, -2, 0);
        LinearLayout link = stack(this, false);
        hit(link, 0, 16, this::manageRtc);
        Glyph wave = new Glyph(this, "volume", WHITE, 24);
        GradientDrawable blue = new GradientDrawable(GradientDrawable.Orientation.TL_BR,
                new int[]{0xff4aabff, 0xff1353ff});
        blue.setCornerRadius(dp(this, 15));
        wave.setBackground(blue);
        add(link, wave, 46, 46, 0);
        gap(link, 13);
        LinearLayout words = stack(this, true);
        route = label(this, "", 17, INK, true);
        detail = label(this, "", 13, GREY, false);
        add(words, route, -1, -2, 0);
        gap(words, 5);
        add(words, detail, -1, -2, 0);
        add(link, words, 0, -2, 1);
        gap(link, 6);
        manage = label(this, "", 14, BLUE, true);
        manage.setBackground(shape(this, 0xffeaf3ff, 22));
        pad(manage, 16, 10);
        add(link, manage, -2, -2, 0);
        add(body, link, -1, -2, 0);
        gap(body, compact ? 18 : 25);
        View divider = new View(this);
        divider.setBackgroundColor(LINE);
        add(body, divider, -1, 1, 0);
        gap(body, compact ? 10 : 17);
        choice(body, "grid", 0xff8056cf, "语音启动器", "说出应用名，直接打开", () -> {
            if (paired()) startActivity(new Intent(this, RtcLauncher.class));
        });
        choice(body, "volume", 0xff07816b, "视听测试", "用红蓝按钮测试语音和响应速度", () -> lab(false));
        choice(body, "cursor", 0xff2166e7, "随机方块", "用 60 秒测试云端模型的视觉点击", () -> {
            if (!occupied()) startActivity(new Intent(this, TargetActivity.class));
        });
        access = choice(body, "focus", 0xff2069e3, "无障碍设置", "", () -> {
            try { startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)); }
            catch (RuntimeException ex) { Toast.makeText(this, "请在系统设置中打开无障碍服务", Toast.LENGTH_LONG).show(); }
        });
        gap(body, 10);

        LinearLayout footer = stack(this, true);
        hint = label(this, "", 13, GREY, false);
        hint.setGravity(Gravity.CENTER);
        add(footer, hint, -1, -2, 0);
        gap(footer, 13);
        LinearLayout share = stack(this, false);
        share.setFilterTouchesWhenObscured(true);
        hit(share, INK, 40, () -> {
            if (sharing()) {
                DiveService.live.dismiss();
                connectRtc();
            } else if (paired()) RtcShare.choose(this, RtcConfig.active);
        });
        pad(share, 10, 10);
        share.setOnLongClickListener(v -> {
            if (sharing()) return false;
            previewBar();
            return true;
        });
        add(share, new Orb(this), 42, 42, 0);
        action = label(this, "输入指令并共享屏幕", 17, WHITE, true);
        action.setGravity(Gravity.CENTER);
        add(share, action, 0, -2, 1);
        add(share, new Glyph(this, "cursor", WHITE, 24), 42, 42, 0);
        add(footer, share, -1, -2, 0);
        add(root, footer, -1, -2, 0);
        root.setOnApplyWindowInsetsListener((view, insets) -> {
            int left = dp(this, margin) + insets.getSystemWindowInsetLeft();
            int right = dp(this, margin) + insets.getSystemWindowInsetRight();
            header.setPadding(left, insets.getSystemWindowInsetTop() + dp(this, 7), right, 0);
            body.setPadding(left, 0, right, 0);
            footer.setPadding(left, dp(this, 8), right, insets.getSystemWindowInsetBottom() + dp(this, 14));
            return insets;
        });
        setContentView(root);
    }

    // Use the live view in this activity only. No overlay or media permission is
    // needed to learn where the stop controls are before the first connection.
    private void previewBar() {
        hidePreview();
        FrameLayout content = findViewById(android.R.id.content);
        LiveBar bar = new LiveBar(this, this::hidePreview, () -> {});
        preview = bar;
        FrameLayout.LayoutParams p = new FrameLayout.LayoutParams(
                Math.min(content.getWidth() - 4, dp(this, 254)), -2, Gravity.TOP | Gravity.LEFT);
        p.leftMargin = (content.getWidth() - p.width) / 2;
        WindowInsets insets = content.getRootWindowInsets();
        p.topMargin = (insets == null ? 0 : insets.getSystemWindowInsetTop()) + dp(this, 6);
        bar.drag = (dx, dy) -> {
            p.leftMargin = Math.max(0, Math.min(content.getWidth() - p.width, p.leftMargin + dx));
            p.topMargin = Math.max(0, Math.min(content.getHeight() - bar.getHeight(), p.topMargin + dy));
            bar.setLayoutParams(p);
        };
        content.addView(bar, p);
        bar.update("浮窗预览", "拖动移位，点按关闭");
    }

    private void hidePreview() {
        LiveBar bar = preview;
        preview = null;
        if (bar != null && bar.getParent() instanceof ViewGroup)
            ((ViewGroup)bar.getParent()).removeView(bar);
    }

    private TextView choice(LinearLayout body, String icon, int tint, String title, String caption, Runnable open) {
        LinearLayout row = stack(this, false);
        hit(row, 0, 16, open);
        pad(row, 0, 13);
        Glyph glyph = new Glyph(this, icon, tint, 21);
        glyph.setBackground(shape(this, (tint & 0xffffff) | 0x15000000, 14));
        add(row, glyph, 42, 42, 0);
        gap(row, 13);
        LinearLayout words = stack(this, true);
        add(words, label(this, title, 16, INK, true), -1, -2, 0);
        gap(words, 5);
        TextView note = label(this, caption, 13, GREY, false);
        add(words, note, -1, -2, 0);
        add(row, words, 0, -2, 1);
        add(row, new Glyph(this, "right", 0xff939faf, 18), 23, 40, 0);
        add(body, row, -1, -2, 0);
        return note;
    }

    private boolean sharing() {
        return DiveService.live != null && DiveService.live.sharing();
    }

    private boolean occupied() {
        if (!sharing()) return false;
        Toast.makeText(this, "请先停止当前屏幕共享", Toast.LENGTH_SHORT).show();
        return true;
    }

    private void lab(boolean pair) {
        if (occupied()) return;
        startActivity(new Intent(this, RtcActivity.class).putExtra("pair", pair));
    }

    private boolean paired() {
        if (occupied()) return false;
        RtcConfig c = RtcVault.restore(this);
        if (c != null && c.canShare()) return true;
        lab(true);
        return false;
    }

    private void manageRtc() {
        if (occupied()) return;
        RtcConfig c = RtcVault.restore(this);
        if (c == null) { lab(true); return; }
        new AlertDialog.Builder(this).setTitle("WebRTC 连接")
                .setMessage(c.label() + "  ·  " + android.text.format.DateFormat.format("HH:mm", c.expiresAt)
                        + " 前有效\n" + detail.getText() + "\n\n打开 Dive 会自动连接。待机时不采集屏幕和麦克风。")
                .setPositiveButton("重新连接", (d, i) -> { RtcStandby.release(); retries = 0; connectRtc(); })
                .setNegativeButton("更换后端", (d, i) -> lab(true))
                .setNeutralButton("解除配对", (d, i) -> {
                    ui.removeCallbacksAndMessages(null);
                    RtcStandby.release();
                    RtcVault.forget(this);
                    refresh();
                }).show();
    }

    private void refresh() {
        RtcConfig c = RtcConfig.active;
        boolean live = sharing();
        boolean online = c != null && RtcStandby.connected();
        badge.setText(online ? "● 已连接" : "WebRTC");
        badge.setTextColor(online ? 0xffafffdf : WHITE);
        boolean verified = online && RtcStandby.verified(c);
        route.setText(c == null ? "WebRTC 后端" : !verified && c.canShare() && !c.forwarded()
                ? (c.directGpu() ? "云 GPU · 仅直连" : "Colab · 仅直连") : c.label());
        detail.setText(c == null ? "配对后，打开 Dive 自动连接" : live || RtcStandby.busy() ? "会话使用中" :
                verified && c.canShare() ? (c.forwarded() ? "已确认加密转发 · 等待共享" : "已确认直连 · 等待共享") :
                online ? "WebRTC 已连接 · 等待共享" : status);
        manage.setText(c == null ? "配对" : "管理");
        access.setText(DiveService.live == null ? "开启 Dive 后即可跨应用操作" : "Dive 已开启，轻点管理权限");
        action.setText(live ? "停止共享" : "输入指令并共享屏幕");
        hint.setText(live ? "正在共享屏幕 · 麦克风关闭" : c == null || !c.canShare() ? "配对后可共享屏幕 · 长按下方按钮预览浮窗" :
                "仅共享画面和文字 · 长按预览浮窗");
    }

    private void connectRtc() {
        if (!resumed) return;
        ui.removeCallbacksAndMessages(null);
        if (sharing()) {
            refresh();
            ui.postDelayed(connect, 500);
            return;
        }
        RtcConfig c = RtcVault.restore(this);
        if (c == null) { RtcStandby.release(); refresh(); return; }
        ui.postDelayed(connect, Math.max(1, c.expiresAt - System.currentTimeMillis()));
        RtcStandby.connect(this, c, message -> {
            if (!resumed || c != RtcConfig.active) return;
            status = message;
            refresh();
            if (message.contains("已断开") && !RtcStandby.busy() && !c.expired() && retries++ < 2) {
                ui.postDelayed(connect, 1800);
            }
        });
    }

    @Override protected void onResume() {
        super.onResume();
        resumed = true;
        retries = 0;
        connectRtc();
        ui.postDelayed(this::refresh, 600);
    }

    @Override protected void onPause() {
        resumed = false;
        hidePreview();
        ui.removeCallbacksAndMessages(null);
        super.onPause();
    }
}
