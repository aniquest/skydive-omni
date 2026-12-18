package studio.dive;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.drawable.GradientDrawable;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;

/** This is both the interactive surface and the sole source of video frames. */
final class OmniBoard extends ViewGroup {
    interface OnHit { void hit(boolean left, boolean red, boolean model); }
    private final Button left, right;
    private boolean redLeft = true;
    private boolean fromModel, testing;
    private Runnable displayed;
    private final OnHit listener;
    int revision = 1;

    OmniBoard(Context context, OnHit listener) {
        super(context);
        this.listener = listener;
        setBackground(Kit.shape(context, 0xfff3f6fb, 22));
        left = tile(true);
        right = tile(false);
        refresh();
    }

    private Button tile(boolean isLeft) {
        Button button = new Button(getContext());
        button.setStateListAnimator(null);
        button.setBackgroundTintList(null);
        button.setOnClickListener(v -> {
            if (testing && !fromModel) return;
            boolean wasRed = redLeft == isLeft;
            if (!testing) redLeft = !redLeft;
            revision++;
            refresh();
            listener.hit(isLeft, wasRed, fromModel);
        });
        addView(button);
        return button;
    }

    private void style(Button button, boolean red) {
        GradientDrawable tile = new GradientDrawable();
        tile.setColor(red ? 0xffe62129 : 0xff1161ef);
        tile.setCornerRadius(getMeasuredWidth() * 25f / 512f);
        button.setBackground(tile);
        button.setContentDescription(red ? "红色按钮" : "蓝色按钮");
    }

    private void refresh() {
        style(left, redLeft);
        style(right, !redLeft);
    }

    @Override protected void onMeasure(int w, int h) {
        int width = MeasureSpec.getSize(w);
        setMeasuredDimension(width, Math.round(width * 224f / 512f));
        int bw = MeasureSpec.makeMeasureSpec(Math.round(width * 208f / 512f), MeasureSpec.EXACTLY);
        int bh = MeasureSpec.makeMeasureSpec(Math.round(width * 120f / 512f), MeasureSpec.EXACTLY);
        left.measure(bw, bh);
        right.measure(bw, bh);
    }

    @Override protected void onSizeChanged(int w, int h, int oldW, int oldH) {
        super.onSizeChanged(w, h, oldW, oldH);
        refresh();
    }

    @Override protected void onLayout(boolean changed, int l, int t, int r, int b) {
        int y = (getHeight() - left.getMeasuredHeight()) / 2;
        for (View button : new View[]{left, right}) {
            int x = Math.round(getWidth() * (button == left ? 32f : 272f) / 512f);
            button.layout(x, y, x + button.getMeasuredWidth(), y + button.getMeasuredHeight());
        }
    }

    void tap(boolean isLeft) {
        fromModel = true;
        try { (isLeft ? left : right).performClick(); }
        finally { fromModel = false; }
    }

    void speedTarget(boolean active, boolean redOnLeft, Runnable onDrawn) {
        testing = active;
        displayed = onDrawn;
        revision++;
        redLeft = redOnLeft;
        refresh();
        int visibility = active && onDrawn == null ? INVISIBLE : VISIBLE;
        left.setVisibility(visibility);
        right.setVisibility(visibility);
        invalidate();
    }

    @Override protected void dispatchDraw(Canvas canvas) {
        super.dispatchDraw(canvas);
        // The first snapshot is requested only after this on-screen draw.
        if (displayed != null) {
            Runnable callback = displayed;
            displayed = null;
            post(callback);
        }
    }

    Bitmap snapshot() {
        Bitmap pixels = Bitmap.createBitmap(512, 224, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(pixels);
        canvas.scale(512f / getWidth(), 224f / getHeight());
        draw(canvas);
        return pixels;
    }
}
