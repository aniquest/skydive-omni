package studio.dive;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.AtomicFile;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.KeyStore;
import java.util.Arrays;
import java.util.Date;
import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

/** One expiring signaling credential. Media grants are never written to this store. */
final class RtcVault {
    private RtcVault() {}
    private static final String PROVIDER = "AndroidKeyStore";
    private static final String ALIAS = "studio.dive.rtc.pair.v1";
    private static final int NONCE = 12;
    private static final Handler TIMER = new Handler(Looper.getMainLooper());
    private static Runnable expiry;

    private static AtomicFile file(Context context) {
        return new AtomicFile(new File(context.getNoBackupFilesDir(), "rtc-pair.v1"));
    }

    private static KeyStore store() throws Exception {
        KeyStore store = KeyStore.getInstance(PROVIDER);
        store.load(null);
        return store;
    }

    private static void activate(Context context, RtcConfig config) {
        if (expiry != null) TIMER.removeCallbacks(expiry);
        Context app = context.getApplicationContext();
        RtcConfig.active = config;
        expiry = () -> {
            synchronized (RtcVault.class) {
                if (RtcConfig.active != config) return;
                if (config.expired()) forget(app);
                else activate(app, config);
            }
        };
        TIMER.postDelayed(expiry, Math.max(1, Math.min(60_000L, config.expiresAt - System.currentTimeMillis())));
    }

    static synchronized boolean save(Context context, RtcConfig config) {
        if (config == null || config.expired()) return false;
        // Retire the previous key even if persisting the replacement fails.
        forget(context);
        byte[] clear = config.vaultBytes();
        boolean saved = false;
        try {
            KeyGenerator generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, PROVIDER);
            generator.init(new KeyGenParameterSpec.Builder(ALIAS,
                    KeyProperties.PURPOSE_ENCRYPT | KeyProperties.PURPOSE_DECRYPT)
                    .setKeySize(256)
                    .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                    .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                    .setRandomizedEncryptionRequired(true)
                    .setKeyValidityStart(new Date(System.currentTimeMillis() - 1000))
                    .setKeyValidityEnd(new Date(config.expiresAt))
                    .build());
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.ENCRYPT_MODE, generator.generateKey());
            cipher.updateAAD(ALIAS.getBytes(StandardCharsets.US_ASCII));
            byte[] iv = cipher.getIV();
            if (iv.length != NONCE) throw new IOException();
            byte[] encrypted = cipher.doFinal(clear);
            AtomicFile target = file(context);
            FileOutputStream output = target.startWrite();
            try {
                output.write(iv);
                output.write(encrypted);
                target.finishWrite(output);
            } catch (Exception e) {
                target.failWrite(output);
                throw e;
            }
            saved = target.getBaseFile().length() == NONCE + encrypted.length;
        } catch (Exception ignored) {
            // Report failure to the caller. Never fall back to a cleartext file.
        } finally {
            Arrays.fill(clear, (byte) 0);
        }
        if (!saved || config.expired()) forget(context);
        if (config.expired()) return false;
        activate(context, config);
        return saved;
    }

    static synchronized RtcConfig restore(Context context) {
        RtcConfig current = RtcConfig.active;
        if (current != null) {
            if (!current.expired()) return current;
            forget(context);
            return null;
        }
        byte[] clear = null;
        try {
            AtomicFile source = file(context);
            if (!source.getBaseFile().exists()) return null;
            if (source.getBaseFile().length() > 256) throw new IOException();
            byte[] sealed = source.readFully();
            if (sealed.length <= NONCE + 16 || sealed.length > 256) throw new IOException();
            SecretKey key = (SecretKey) store().getKey(ALIAS, null);
            if (key == null) throw new IOException();
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.DECRYPT_MODE, key, new GCMParameterSpec(128, sealed, 0, NONCE));
            cipher.updateAAD(ALIAS.getBytes(StandardCharsets.US_ASCII));
            clear = cipher.doFinal(sealed, NONCE, sealed.length - NONCE);
            RtcConfig config = new RtcConfig(new String(clear, StandardCharsets.US_ASCII));
            if (config.expired()) throw new IOException();
            activate(context, config);
            return config;
        } catch (Exception ignored) {
            forget(context);
            return null;
        } finally {
            if (clear != null) Arrays.fill(clear, (byte) 0);
        }
    }

    static synchronized void forget(Context context) {
        if (expiry != null) TIMER.removeCallbacks(expiry);
        expiry = null;
        RtcConfig.active = null;
        try { file(context).delete(); } catch (RuntimeException ignored) {}
        try { store().deleteEntry(ALIAS); } catch (Exception ignored) {}
    }
}
