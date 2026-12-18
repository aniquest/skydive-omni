package studio.dive;

import android.app.Dialog;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.drawable.ColorDrawable;
import android.text.InputFilter;
import android.view.*;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import static android.view.WindowManager.LayoutParams.*;
import static studio.dive.Kit.*;

/** Focusable only while typing. The live pill remains draggable and can stop the share. */
final class CommandEditor extends Dialog {
    private final EditText field;
    private final LiveBar.Submit submit;
    private boolean focused;

    static View keyboard(Context c, Runnable open) {
        View icon = new View(c) {
            final Paint ink = new Paint(Paint.ANTI_ALIAS_FLAG);
            @Override protected void onDraw(Canvas canvas) {
                float size = dp(c, 22);
                canvas.translate((getWidth()-size)/2, (getHeight()-size)/2);
                canvas.scale(size/24, size/24);
                ink.setColor(WHITE);
                ink.setStyle(Paint.Style.STROKE);
                ink.setStrokeWidth(1.65f);
                canvas.drawRoundRect(1, 4, 23, 20, 3, 3, ink);
                ink.setStyle(Paint.Style.FILL);
                for (int x = 5; x <= 19; x += 3) {
                    canvas.drawCircle(x+1, 8.5f, .9f, ink);
                    canvas.drawCircle(x+1, 12, .9f, ink);
                }
                canvas.drawRoundRect(7, 15, 17, 16.7f, 1, 1, ink);
            }
        };
        hit(icon, 0, 22, open);
        icon.setContentDescription("输入指令");
        return icon;
    }

    CommandEditor(Context c, int y, LiveBar.Submit submit) {
        super(c, android.R.style.Theme_Material_Dialog_NoActionBar);
        this.submit = submit;
        Window window = getWindow();
        window.setType(TYPE_ACCESSIBILITY_OVERLAY);
        window.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        window.clearFlags(FLAG_DIM_BEHIND);
        window.addFlags(FLAG_NOT_TOUCH_MODAL);
        window.setSoftInputMode(SOFT_INPUT_STATE_ALWAYS_VISIBLE | SOFT_INPUT_ADJUST_RESIZE);
        setCanceledOnTouchOutside(false);

        LinearLayout row = stack(c, false);
        row.setBackground(shape(c, 0xff101217, 28));
        pad(row, 6, 4);
        add(row, button(c, "close", "取消输入", 0xffc2c8d2, this::cancel), 42, -1, 0);
        field = new EditText(c) {
            @Override public boolean onKeyPreIme(int code, KeyEvent event) {
                if (code != KeyEvent.KEYCODE_BACK) return super.onKeyPreIme(code, event);
                if (event.getAction() == KeyEvent.ACTION_UP && !event.isCanceled()) cancel();
                return true;
            }
        };
        field.setSingleLine();
        field.setTextSize(16);
        field.setTextColor(WHITE);
        field.setBackground(null);
        field.setHint("输入新任务");
        field.setHintTextColor(0xffaeb6c2);
        field.setFilters(new InputFilter[]{new InputFilter.LengthFilter(500)});
        field.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        field.setImeOptions(EditorInfo.IME_ACTION_SEND | EditorInfo.IME_FLAG_NO_FULLSCREEN);
        field.setOnEditorActionListener((v, action, key) -> {
            if (key != null) {
                if (key.getKeyCode() != KeyEvent.KEYCODE_ENTER &&
                        key.getKeyCode() != KeyEvent.KEYCODE_NUMPAD_ENTER) return false;
                if (key.getAction() != KeyEvent.ACTION_UP || key.isCanceled()) return true;
            } else if (action != EditorInfo.IME_ACTION_SEND && action != EditorInfo.IME_ACTION_DONE)
                return false;
            send();
            return true;
        });
        pad(field, 4, 0);
        add(row, field, 0, -1, 1);
        gap(row, 6);
        TextView send = label(c, "发送", 15, WHITE, true);
        send.setGravity(Gravity.CENTER);
        hit(send, BLUE, 24, this::send);
        add(row, send, 64, 46, 0);
        setContentView(row);
        WindowManager.LayoutParams p = window.getAttributes();
        p.gravity = Gravity.TOP | Gravity.CENTER_HORIZONTAL;
        p.y = y;
        p.width = Math.min(c.getResources().getDisplayMetrics().widthPixels - dp(c, 24), dp(c, 414));
        p.height = dp(c, 56);
        p.windowAnimations = 0;
        window.setAttributes(p);
        field.requestFocus();
    }

    private void send() {
        if (!isShowing()) return;
        String text = field.getText().toString().trim();
        if (text.isEmpty()) {
            field.setError("请先输入指令");
        } else if (submit.submit(text)) {
            dismiss();
        } else {
            field.setError("未发送，请稍后重试");
        }
    }

    @Override public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) {
            focused = true;
            field.requestFocus();
            field.post(() -> {
                if (isShowing() && field.hasWindowFocus())
                    field.getContext().getSystemService(InputMethodManager.class)
                            .showSoftInput(field, InputMethodManager.SHOW_IMPLICIT);
            });
        } else if (focused && isShowing()) {
            field.post(() -> { if (isShowing() && !field.hasWindowFocus()) cancel(); });
        }
    }

    @Override public void dismiss() {
        if (field.isAttachedToWindow()) Kit.hide(field);
        super.dismiss();
    }
}
