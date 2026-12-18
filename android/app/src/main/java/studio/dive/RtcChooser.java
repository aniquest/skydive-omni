package studio.dive;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.media.projection.*;
import android.os.*;
import android.provider.Settings;
import android.view.*;
import android.widget.*;
import java.util.ArrayList;
import static studio.dive.Kit.*;

/** One explicit screen-sharing request. Never retain a projection grant across recreation. */
@android.annotation.TargetApi(34)
public final class RtcChooser extends Activity {
    private static final int IDLE = 0, ACCESS = 1, PERMISSIONS = 40, PROJECTION = 41, GRANTED = 42, SENT = 43;
    private RtcConfig config;
    private Intent permission;
    private TextView authorize;
    private EditText task;
    private CheckBox micToggle;
    private int stage = IDLE;

    static void begin(Activity a, RtcConfig config) {
        if (config == null || !config.canShare() || config.expired() ||
                !config.samePairing(RtcConfig.active)) return;
        a.startActivity(new Intent(a, RtcChooser.class));
    }

    private boolean valid() {
        return !isFinishing() && !isDestroyed() && config != null && config.canShare()
                && !config.expired() && config.samePairing(RtcConfig.active)
                && getSystemService(PowerManager.class).isInteractive()
                && !getSystemService(KeyguardManager.class).isKeyguardLocked();
    }

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        if (Build.VERSION.SDK_INT < 34 || state != null) { finish(); return; }
        config = RtcVault.restore(this);
        if (!valid()) { abort("请解锁手机并检查云端配对"); return; }
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
        getWindow().setDecorFitsSystemWindows(false);
        LinearLayout page = stack(this, true);
        page.setBackgroundColor(WHITE);
        page.setOnApplyWindowInsetsListener((v, insets) -> {
            android.graphics.Insets i = insets.getInsets(WindowInsets.Type.systemBars() |
                    WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
            v.setPadding(i.left + dp(this, 22), i.top + dp(this, 8),
                    i.right + dp(this, 22), i.bottom + dp(this, 16));
            return insets;
        });
        LinearLayout title = stack(this, false);
        add(title, label(this, "实时语音 / 文字指令", 23, INK, true), 0, -2, 1);
        add(title, button(this, "close", "取消共享", INK, this::finish), 48, 48, 0);
        add(page, title, -1, -2, 0);

        ScrollView scroll = new ScrollView(this);
        LinearLayout body = stack(this, true);
        scroll.addView(body, -1, -2);
        add(page, scroll, -1, 0, 1);
        gap(body, 16);
        TextView route = label(this, config.forwarded() ?
                "Colab · Mac 仅转发加密数据包" : config.directGpu() ? "云 GPU · WebRTC 加密直连" : "Colab · WebRTC 加密直连", 14, BLUE, true);
        route.setBackground(shape(this, 0xffeaf3ff, 14));
        pad(route, 14, 12);
        add(body, route, -1, -2, 0);
        gap(body, 22);
        add(body, label(this, "想让 Dive 做什么？", 18, INK, true), -1, -2, 0);
        gap(body, 12);
        task = new EditText(this);
        task.setHint("输入任务，或稍后在浮窗中输入");
        task.setTextSize(16);
        task.setTextColor(INK);
        task.setHintTextColor(GREY);
        task.setBackground(shape(this, SOFT, 18));
        task.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(500)});
        task.setInputType(android.text.InputType.TYPE_CLASS_TEXT | android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        task.setGravity(Gravity.TOP | Gravity.START);
        task.setSaveEnabled(false);
        task.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        pad(task, 16, 15);
        add(body, task, -1, 112, 0);
        gap(body, 14);
        micToggle = new CheckBox(this);
        micToggle.setText("开启麦克风（边看边说，实时语音控制）");
        micToggle.setTextSize(15);
        micToggle.setTextColor(INK);
        micToggle.setChecked(true);
        add(body, micToggle, -1, -2, 0);
        gap(body, 18);
        paragraph(body, "云端会持续接收整屏画面，开启麦克风后可直接语音下单或用文字任务。", true);
        paragraph(body, "Dive 会用无障碍服务直接点击、输入和切换应用，可能误操作。请先隐藏私人通知，避开密码和支付页面。", false);
        paragraph(body, "共享最长 90 秒。点浮窗键盘可换任务，点停止键或通知可结束共享。", false);
        paragraph(body, "按系统提示允许通知、开启 Dive 无障碍服务并确认录屏授权。", false);
        gap(page, 10);
        authorize = label(this, "共享屏幕并开始", 16, WHITE, true);
        authorize.setGravity(Gravity.CENTER);
        authorize.setFilterTouchesWhenObscured(true);
        hit(authorize, BLUE, 26, this::requestAccess);
        add(page, authorize, -1, 52, 0);
        setContentView(page);
    }

    private void paragraph(LinearLayout body, String text, boolean bold) {
        TextView line = label(this, text, bold ? 18 : 15, bold ? INK : GREY, bold);
        line.setLineSpacing(dp(this, 4), 1);
        add(body, line, -1, -2, 0);
        gap(body, 18);
    }

    private void requestAccess() {
        if (stage != IDLE) return;
        if (!valid()) { abort("共享条件已变化，请重新开始"); return; }
        hide(task);
        authorize.setEnabled(false);
        authorize.setAlpha(.5f);
        if (DiveService.live != null) { permissions(); return; }
        stage = ACCESS;
        try { startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)); }
        catch (RuntimeException e) { abort("无法打开无障碍设置"); }
    }

    private void permissions() {
        if (!valid() || DiveService.live == null) { abort("未开启 Dive 无障碍服务，已取消共享"); return; }
        DiveService.live.dismiss();
        ArrayList<String> missing = new ArrayList<>();
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED)
            missing.add(Manifest.permission.POST_NOTIFICATIONS);
        if (micToggle.isChecked() && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED)
            missing.add(Manifest.permission.RECORD_AUDIO);
        if (missing.isEmpty()) { project(); return; }
        stage = PERMISSIONS;
        try { requestPermissions(missing.toArray(new String[0]), PERMISSIONS); }
        catch (RuntimeException e) { abort("无法申请所需权限"); }
    }

    @Override public void onRequestPermissionsResult(int code, String[] p, int[] result) {
        super.onRequestPermissionsResult(code, p, result);
        if (code != PERMISSIONS || stage != PERMISSIONS || isFinishing()) return;
        if (result.length == 0) { finish(); return; }
        project();
    }

    private boolean allowed() {
        boolean audioOk = !micToggle.isChecked() ||
                checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
        return valid() && DiveService.live != null && audioOk
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
                && getSystemService(NotificationManager.class).areNotificationsEnabled();
    }

    private void project() {
        if (!allowed()) { abort("请检查配对、无障碍、通知权限"); return; }
        stage = PROJECTION;
        try {
            MediaProjectionManager manager = getSystemService(MediaProjectionManager.class);
            startActivityForResult(manager.createScreenCaptureIntent(
                    MediaProjectionConfig.createConfigForDefaultDisplay()), PROJECTION);
        } catch (RuntimeException e) { abort("系统无法发起屏幕共享"); }
    }

    @Override protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        if (code != PROJECTION || stage != PROJECTION || isFinishing()) return;
        if (result != RESULT_OK || data == null) { finish(); return; }
        permission = data;
        stage = GRANTED;
    }

    @Override protected void onPostResume() {
        super.onPostResume();
        if (isFinishing() || isDestroyed()) return;
        if (stage == ACCESS) { permissions(); return; }
        if (stage != GRANTED) return;
        Intent grant = permission;
        permission = null;
        stage = SENT;
        if (grant == null || !allowed()) { abort("共享条件已改变，已取消"); return; }
        RtcShare.start(this, config, grant, task.getText().toString().trim(), micToggle.isChecked());
        task.setText("");
    }

    void abort(String message) {
        permission = null;
        Toast.makeText(this, message, Toast.LENGTH_LONG).show();
        finish();
    }

    @Override protected void onDestroy() {
        permission = null;
        config = null;
        super.onDestroy();
    }
}
