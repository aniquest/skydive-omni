package studio.dive;

import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.media.projection.MediaProjection;
import android.net.ConnectivityManager;
import android.net.NetworkCapabilities;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.util.Log;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.LockSupport;
import org.webrtc.*;
import org.webrtc.audio.JavaAudioDeviceModule;
import static org.webrtc.MediaStreamTrack.MediaType.*;
import static org.webrtc.PeerConnection.*;

/** Single-use WebRTC offerer. All callbacks into the activity/service run on the main looper. */
final class RtcPeer {
    interface Listener {
        void offer(String sdp);
        void open();
        void selectedRoute(boolean relayed);
        void message(String text);
        void error(String reason);
    }

    private static final String TAG = "DiveRTC";
    static final String NO_ADDRESS = "未找到可连接的网络地址";
    private static final int FPS = 15, RATE = 16000;
    private static boolean initialized;
    private static synchronized void initialize(Context app) {
        if (initialized) return;
        PeerConnectionFactory.initialize(PeerConnectionFactory.InitializationOptions.builder(app)
                .setEnableInternalTracer(false).createInitializationOptions());
        initialized = true;
    }

    private final Context app;
    private final Listener listener;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final HandlerThread thread = new HandlerThread("Dive-RTC");
    private final Handler worker;
    private final AtomicBoolean closed = new AtomicBoolean(), started = new AtomicBoolean();
    private final AtomicBoolean failed = new AtomicBoolean(), frameBusy = new AtomicBoolean();
    private final Object channelLock = new Object();
    private final PcmInput input = new PcmInput();
    private volatile AudioRecord recorder;
    private volatile boolean microphone, videoOnly, enabled, contentVisible;
    private volatile Intent projection;
    private int width, height;
    private volatile boolean opened;
    private boolean localSet, offered, answered, attached, projected, waitingForAddresses;
    private boolean direct, gatheringGrace;
    private PeerConnectionFactory factory;
    private PeerConnection peer;
    private DataChannel channel;
    private VideoSource video;
    private AudioSource audio;
    private VideoTrack videoTrack;
    private AudioTrack audioTrack;
    private JavaAudioDeviceModule adm;
    private RtpSender audioSender, videoSender;
    private ScreenCapturerAndroid screen;
    private SurfaceTextureHelper textures;
    private ProjectionFrames projectionFrames;
    private EglBase egl;
    private ByteBuffer rgba;
    private long videoFrames;

    RtcPeer(Context context, Listener listener) {
        app = context.getApplicationContext();
        this.listener = listener;
        thread.start();
        worker = new Handler(thread.getLooper());
    }

    private void run(Runnable r) {
        if (closed.get()) return;
        worker.post(() -> {
            if (closed.get() || failed.get()) return;
            try { r.run(); }
            catch (RuntimeException | LinkageError e) {
                Log.e(TAG, "RTC operation failed: " + e.getClass().getSimpleName());
                fail("WebRTC 处理失败，请检查设备支持与授权");
            }
        });
    }
    private void notifyMain(Runnable r) {
        ui.post(() -> { if (!closed.get() && !failed.get()) r.run(); });
    }
    private void fail(String reason) {
        if (closed.get() || !failed.compareAndSet(false, true)) return;
        enabled = false;
        Log.w(TAG, reason);
        ui.post(() -> {
            if (closed.get()) return;
            close();
            listener.error(reason);
        });
    }

    // Standby establishes only ICE, DTLS and the reliable data channel. It takes no
    // projection token and never gets a microphone flag or attaches a source.
    void start(String stun) {
        if (!started.compareAndSet(false, true) || closed.get()) return;
        run(() -> create(stun == null ? "" : stun.trim()));
    }

    private void create(String stun) {
        initialize(app);
        List<IceServer> servers = new ArrayList<>();
        direct = !stun.isEmpty();
        if (direct) {
            if (!stun.startsWith("stun:")) stun = "stun:" + stun;
            servers.add(IceServer.builder(stun).createIceServer());
            servers.add(IceServer.builder("stun:stun.cloudflare.com:3478").createIceServer());
        }
        RTCConfiguration cfg = new RTCConfiguration(servers);
        if (direct) {
            ConnectivityManager cm = app.getSystemService(ConnectivityManager.class);
            NetworkCapabilities caps = cm == null ? null : cm.getNetworkCapabilities(cm.getActiveNetwork());
            boolean vpn = caps != null && caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN);
            if (vpn) cfg.networkPreference = AdapterType.VPN;
            cfg.tcpCandidatePolicy = TcpCandidatePolicy.DISABLED;
            Log.i(TAG, "ICE direct default_vpn=" + vpn);
        }
        cfg.sdpSemantics = SdpSemantics.UNIFIED_PLAN;
        cfg.bundlePolicy = BundlePolicy.MAXBUNDLE;
        cfg.continualGatheringPolicy = ContinualGatheringPolicy.GATHER_ONCE;
        adm = JavaAudioDeviceModule.builder(app)
                .setInputSampleRate(RATE).setUseStereoInput(false)
                .setAudioFormat(AudioFormat.ENCODING_PCM_16BIT)
                .setUseHardwareNoiseSuppressor(false).setUseHardwareAcousticEchoCanceler(false)
                .setAudioBufferCallback(input::fill)
                .setAudioRecordErrorCallback(new JavaAudioDeviceModule.AudioRecordErrorCallback() {
                    public void onWebRtcAudioRecordInitError(String msg) { fail("音频输入初始化失败"); }
                    public void onWebRtcAudioRecordStartError(JavaAudioDeviceModule.AudioRecordStartErrorCode code, String msg) {
                        fail("音频输入无法启动，请检查麦克风权限");
                    }
                    public void onWebRtcAudioRecordError(String msg) { fail("音频输入已中断"); }
                }).createAudioDeviceModule();
        // The SDK may initialise the ADM while negotiating. Keep its native input
        // disabled permanently, including during live sessions. We supply all PCM.
        adm.setAudioRecordEnabled(false);
        factory = PeerConnectionFactory.builder().setAudioDeviceModule(adm)
                .setVideoEncoderFactory(new SoftwareVideoEncoderFactory())
                .setVideoDecoderFactory(new SoftwareVideoDecoderFactory()).createPeerConnectionFactory();
        peer = factory.createPeerConnection(cfg, new Events());
        if (peer == null) { fail("无法建立 WebRTC 会话"); return; }
        peer.setAudioPlayout(false);
        peer.setAudioRecording(false);
        // Negotiate both m-lines without attaching any media before the explicit start.
        audioSender = sender(MEDIA_TYPE_AUDIO, "opus");
        videoSender = sender(MEDIA_TYPE_VIDEO, "VP8");
        DataChannel.Init init = new DataChannel.Init();
        init.ordered = true;
        init.maxRetransmits = -1;
        init.maxRetransmitTimeMs = -1;
        init.negotiated = false;
        synchronized (channelLock) {
            channel = peer.createDataChannel("dive", init);
            if (channel == null) { fail("无法创建数据通道"); return; }
            channel.registerObserver(new ChannelEvents());
        }
        worker.postDelayed(gatherTimeout, 25000);
        peer.createOffer(new Sdp() {
            @Override public void onCreateSuccess(SessionDescription sdp) {
                run(() -> peer.setLocalDescription(new Sdp() {
                    @Override public void onSetSuccess() { run(() -> { localSet = true; publishOffer(); }); }
                }, sdp));
            }
        }, new MediaConstraints());
    }

    private RtpSender sender(MediaStreamTrack.MediaType kind, String name) {
        RtpTransceiver tx = peer.addTransceiver(kind, new RtpTransceiver.RtpTransceiverInit(
                RtpTransceiver.RtpTransceiverDirection.SEND_ONLY, Collections.singletonList("dive")));
        List<RtpCapabilities.CodecCapability> codecs = new ArrayList<>();
        for (RtpCapabilities.CodecCapability c : factory.getRtpSenderCapabilities(kind).codecs)
            if (name.equalsIgnoreCase(c.name)) codecs.add(c);
        if (codecs.isEmpty() || tx.setCodecPreferences(codecs).isError())
            throw new IllegalStateException("codec unavailable");
        return tx.getSender();
    }

    private final Runnable gatherTimeout = () -> run(() -> {
        publishOffer(true);
        if (!offered) fail("ICE 地址收集超时，请检查网络或 STUN 地址");
    });
    private void publishOffer() {
        publishOffer(false);
    }
    private void publishOffer(boolean allowPartial) {
        if (!localSet || offered) return;
        boolean complete = peer.iceGatheringState() == IceGatheringState.COMPLETE;
        if (!complete && !(direct && allowPartial)) return;
        SessionDescription local = peer.getLocalDescription();
        // Non-trickle signaling sends exactly one snapshot. Other interfaces may
        // still be waiting on STUN when a usable mapping is already in this SDP.
        if (!complete && (local == null || !IceOffer.hasMappedUdp4(local.description))) return;
        if (local == null || !local.description.contains("a=candidate:")) {
            // On cold startup localDescription may lag the COMPLETE callback.
            if (!waitingForAddresses) {
                waitingForAddresses = true;
                worker.postDelayed(() -> run(() -> {
                    publishOffer();
                    if (!offered) fail(NO_ADDRESS);
                }), 450);
            }
            return;
        }
        offered = true;
        worker.removeCallbacks(gatherTimeout);
        Log.i(TAG, "Non-trickle offer ready, Opus + VP8 + dive complete=" + complete
                + " mapped_v4=" + IceOffer.hasMappedUdp4(local.description));
        notifyMain(() -> listener.offer(local.description));
    }

    void answer(String sdp) {
        run(() -> {
            if (answered || !offered) return;
            if (sdp == null || sdp.trim().isEmpty()) { fail("缺少远端 SDP"); return; }
            answered = true;
            String body = sdp.trim().replace("\r\n", "\n").replace("\n", "\r\n") + "\r\n";
            peer.setRemoteDescription(new Sdp() {
                @Override public void onSetSuccess() { Log.i(TAG, "Remote answer applied"); }
            }, new SessionDescription(SessionDescription.Type.ANSWER, body));
        });
    }

    private class Sdp implements SdpObserver {
        public void onCreateSuccess(SessionDescription sdp) {}
        public void onSetSuccess() {}
        public void onCreateFailure(String why) { fail("无法创建 WebRTC 描述"); }
        public void onSetFailure(String why) { fail("无法应用 WebRTC 描述，请检查对端配置"); }
    }

    private static String candidateType(Map<String,RTCStats> rows,Object id) {
        RTCStats row = rows.get(id);
        return row==null ? "unknown" : String.valueOf(row.getMembers().get("candidateType"));
    }

    // Log the selected path, never the SDP, IP addresses, ports or ICE secrets.
    private void routeStats() {
        if(closed.get() || peer==null)return;
        peer.getStats(report -> {
            Map<String,RTCStats> rows=report.getStatsMap();
            for (RTCStats row:rows.values()) {
                if(!"transport".equals(row.getType()))continue;
                RTCStats selected=rows.get(row.getMembers().get("selectedCandidatePairId"));
                if(selected==null)continue;
                Map<String,Object> pair=selected.getMembers();
                String local=candidateType(rows,pair.get("localCandidateId"));
                String remote=candidateType(rows,pair.get("remoteCandidateId"));
                Object rtt=pair.get("currentRoundTripTime");
                Log.i(TAG,"ICE selected local="+local+" remote="+remote+
                        " state="+pair.get("state")+" rtt_ms="+
                        (rtt instanceof Number ? Math.round(1000*((Number)rtt).doubleValue()) : -1));
                if ("succeeded".equals(pair.get("state")) &&
                        local.matches("host|srflx|prflx|relay") && remote.matches("host|srflx|prflx|relay")) {
                    boolean relayed = local.equals("relay") || remote.equals("relay");
                    notifyMain(() -> listener.selectedRoute(relayed));
                }
                return;
            }
            for (RTCStats row:rows.values()) {
                if(!"candidate-pair".equals(row.getType()))continue;
                Map<String,Object> pair=row.getMembers();
                Log.i(TAG,"ICE check local="+candidateType(rows,pair.get("localCandidateId"))+
                        " remote="+candidateType(rows,pair.get("remoteCandidateId"))+
                        " state="+pair.get("state")+" sent="+pair.get("requestsSent")+
                        " incoming="+pair.get("requestsReceived")+" replies="+pair.get("responsesReceived"));
            }
        });
    }

    private final class Events implements PeerConnection.Observer {
        public void onIceGatheringChange(IceGatheringState state) {
            if (state == IceGatheringState.COMPLETE) run(RtcPeer.this::publishOffer);
        }
        public void onConnectionChange(PeerConnectionState state) {
            Log.i(TAG, "Connection " + state);
            if(state==PeerConnectionState.CONNECTING)worker.postDelayed(() -> {
                if(!opened)routeStats();
            },4500);
            if(state==PeerConnectionState.CONNECTED)worker.postDelayed(RtcPeer.this::routeStats,500);
            if (state == PeerConnectionState.FAILED || state == PeerConnectionState.CLOSED ||
                    (opened && state == PeerConnectionState.DISCONNECTED))
                fail("WebRTC 连接已断开");
        }
        public void onIceConnectionChange(IceConnectionState state) {
            if (state == IceConnectionState.FAILED) fail("ICE 连接失败，请检查两端网络");
        }
        public void onIceCandidate(IceCandidate c) {
            run(() -> {
                if (!direct || offered || gatheringGrace || !IceOffer.hasMappedUdp4(c.sdp)) return;
                gatheringGrace = true;
                Log.i(TAG, "ICE UDP mapping ready");
                worker.postDelayed(() -> run(() -> {
                    gatheringGrace = false;
                    publishOffer(true);
                }), 800);
            });
        }
        public void onIceCandidatesRemoved(IceCandidate[] c) {}
        public void onSignalingChange(SignalingState state) {}
        public void onIceConnectionReceivingChange(boolean receiving) {}
        public void onAddStream(MediaStream stream) {}
        public void onRemoveStream(MediaStream stream) {}
        public void onDataChannel(DataChannel other) { run(() -> { other.close(); other.dispose(); }); }
        public void onRenegotiationNeeded() {}
    }

    private final class ChannelEvents implements DataChannel.Observer {
        public void onBufferedAmountChange(long previous) {}
        public void onStateChange() {
            run(() -> {
                DataChannel.State state = channel.state();
                if (state == DataChannel.State.OPEN && !opened) {
                    opened = true;
                    Log.i(TAG, "Ordered data channel open");
                    notifyMain(listener::open);
                    worker.postDelayed(RtcPeer.this::routeStats, 850);
                } else if (state == DataChannel.State.CLOSING || state == DataChannel.State.CLOSED) {
                    fail("数据通道已关闭");
                }
            });
        }
        public void onMessage(DataChannel.Buffer buffer) {
            if (buffer.binary || buffer.data.remaining() > 65536) return;
            String text = StandardCharsets.UTF_8.decode(buffer.data.duplicate()).toString();
            run(() -> notifyMain(() -> listener.message(text)));
        }
    }

    boolean send(String text) {
        if (text == null || closed.get() || failed.get()) return false;
        synchronized (channelLock) {
            if (channel == null || channel.state() != DataChannel.State.OPEN || channel.bufferedAmount() > 262144)
                return false;
            return channel.send(new DataChannel.Buffer(StandardCharsets.UTF_8.encode(text), false));
        }
    }

    void media(Intent projection, int width, int height, boolean microphone, boolean videoOnly) {
        if (closed.get() || failed.get() || !opened || enabled) return;
        this.videoOnly = videoOnly;
        this.microphone = microphone && !videoOnly;
        this.projection = projection == null ? null : new Intent(projection);
        this.width = width;
        this.height = height;
        enabled = true;
        run(this::attach);
    }

    private void attach() {
        if (projection != null && projected) { fail("请重新授权共享窗口"); return; }
        if (!videoOnly && audio == null) {
            MediaConstraints constraints = new MediaConstraints();
            if (!microphone) {
                for (String key : new String[]{"googAutoGainControl","googNoiseSuppression",
                                              "googEchoCancellation","googHighpassFilter"})
                    constraints.optional.add(new MediaConstraints.KeyValuePair(key, "false"));
            }
            audio = factory.createAudioSource(constraints);
            audioTrack = factory.createAudioTrack("dive-audio", audio);
        }
        if (video == null) {
            video = factory.createVideoSource(true);
            videoTrack = factory.createVideoTrack("dive-video", video);
            // ProjectionFrames paces the fixed-size virtual display before the GPU
            // readback. A second frame dropper could discard a final screen change.
            if (projection == null && width > 0 && height > 0) video.adaptOutputFormat(width, height, FPS);
        }
        if (!enabled || closed.get()) return;
        if (projection != null) {
            egl = EglBase.create();
            textures = SurfaceTextureHelper.create("Dive-Window", egl.getEglBaseContext());
            if (textures == null) { fail("无法初始化窗口纹理"); return; }
            screen = new ScreenCapturerAndroid(projection, new MediaProjection.Callback() {
                @Override public void onStop() { if (enabled) fail("系统已结束窗口共享"); }
                @Override public void onCapturedContentVisibilityChanged(boolean visible) {
                    contentVisible = visible;
                    if (!visible && enabled) fail("共享的应用已不可见");
                    // A static display's only update may have been discarded while
                    // waiting for visibility. Ask the helper for a fresh delivery.
                    if (visible && enabled && !closed.get() && screen.getNumCapturedFrames() > 0)
                        textures.forceFrame();
                    if (visible) run(() -> {
                        if (enabled && !attached && contentVisible) bindTracks();
                    });
                }
            });
            projectionFrames = new ProjectionFrames(textures.getHandler(), video.getCapturerObserver());
            screen.initialize(textures, app, projectionFrames);
            projected = true;
            screen.startCapture(width, height, FPS);
            worker.postDelayed(() -> {
                if (enabled && !contentVisible) fail("系统未确认共享窗口可见，已停止");
            }, 4000);
            return;
        }
        video.getCapturerObserver().onCapturerStarted(true);
        bindTracks();
    }

    // ScreenCapturerAndroid delivers frames on the texture looper. Repeats and
    // cleanup use that same looper so a cached buffer cannot be released mid-send.
    private final class ProjectionFrames implements CapturerObserver, Runnable {
        private final Handler capture;
        private final CapturerObserver sink;
        private VideoFrame.I420Buffer latest;
        private int rotation;
        private long nextFrameNs;
        private boolean refreshPending, firstRepeat;
        private final Runnable refresh = () -> {
            refreshPending = false;
            if (!active()) { clear(); return; }
            // SurfaceTextureHelper owns the newest texture, even if the display
            // stopped producing frames during our rate-limit interval.
            textures.forceFrame();
        };

        ProjectionFrames(Handler capture, CapturerObserver sink) {
            this.capture = capture;
            this.sink = sink;
        }
        private boolean active() {
            return enabled && contentVisible && !closed.get() && !failed.get();
        }
        public void onCapturerStarted(boolean ok) { sink.onCapturerStarted(ok); }
        public void onCapturerStopped() {
            clear();
            sink.onCapturerStopped();
        }
        public void onFrameCaptured(VideoFrame frame) {
            if (!active()) return;
            long remaining = nextFrameNs - System.nanoTime();
            if (remaining > 0) {
                if (!refreshPending) {
                    capture.removeCallbacks(this);
                    refreshPending = true;
                    capture.postDelayed(refresh, (remaining + 999999L) / 1000000L);
                }
                return; // release the texture immediately; never queue VideoFrames
            }
            clear();
            // Never retain the source texture. Feed this same conversion to the
            // software encoder and keep one independent I420 reference for idle time.
            try {
                latest = frame.getBuffer().toI420();
            } catch (RuntimeException e) {
                fail("无法转换共享画面"); return;
            }
            if (latest == null) { fail("无法读取共享画面"); return; }
            rotation = frame.getRotation();
            firstRepeat = true;
            run();
        }
        @Override public void run() {
            if (!active() || latest == null) { clear(); return; }
            // Use a single monotonic clock for real and repeated frames. A new
            // screen update cancels the pending repeat and immediately replaces it.
            long now = System.nanoTime();
            nextFrameNs = now + 1000000000L / FPS;
            VideoFrame frame = new VideoFrame(latest, rotation, now);
            frame.retain();
            try { sink.onFrameCaptured(frame); }
            catch (RuntimeException e) { fail("无法发送共享画面"); }
            finally { frame.release(); }
            // Promptly give the VP8 receiver a following timestamp after a
            // one-frame change. A static screen then needs only a slow heartbeat.
            int delay = firstRepeat ? 85 : 300;
            firstRepeat = false;
            if (active()) capture.postDelayed(this, delay);
            else clear();
        }
        void clear() {
            capture.removeCallbacks(this);
            capture.removeCallbacks(refresh);
            refreshPending = false;
            if (latest != null) { latest.release(); latest = null; }
        }
    }

    private void bindTracks() {
        if (!enabled || closed.get()) return;
        if (microphone && !startMicrophone()) return;
        if (!enabled || closed.get()) return;
        peer.setAudioRecording(!videoOnly);
        if (!videoSender.setTrack(videoTrack, false) || (!videoOnly && !audioSender.setTrack(audioTrack, false))) {
            fail("无法绑定媒体轨道"); return;
        }
        attached = true;
        Log.i(TAG, "Media started: " + (videoOnly ? "text only" : microphone ? "mic" : "external PCM") +
                " / " + (projection == null ? "bitmap" : "selected display"));
    }

    // Worker thread only, after explicit user start and server ready. For a window
    // session we also wait for Android to confirm that the selected app is visible.
    private boolean startMicrophone() {
        if (app.checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) !=
                android.content.pm.PackageManager.PERMISSION_GRANTED) {
            fail("请先授权麦克风"); return false;
        }
        try {
            int mono = AudioFormat.CHANNEL_IN_MONO, pcm = AudioFormat.ENCODING_PCM_16BIT;
            int min = AudioRecord.getMinBufferSize(RATE, mono, pcm);
            if (min <= 0) { fail("麦克风不支持 16 kHz 单声道"); return false; }
            AudioRecord mic = new AudioRecord(MediaRecorder.AudioSource.MIC, RATE, mono, pcm,
                    Math.max(3200, min * 2));
            recorder = mic;
            if (!enabled || closed.get()) return false;
            if (mic.getState() == AudioRecord.STATE_INITIALIZED) {
                mic.startRecording();
                if (mic.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) return true;
            }
        } catch (RuntimeException e) {
            Log.w(TAG, "Microphone: " + e.getClass().getSimpleName());
        }
        fail("无法启动麦克风，请检查授权和设备占用");
        return false;
    }

    private void detach() {
        attached = false;
        peer.setAudioRecording(false);
        audioSender.setTrack(null, false);
        videoSender.setTrack(null, false);
        if (screen != null) stopProjection();
        else if (video != null) video.getCapturerObserver().onCapturerStopped();
        Log.i(TAG, "Media stopped");
    }

    // Android ARGB_8888 bytes on supported little-endian ABIs are RGBA, libyuv ABGR.
    // Caller may recycle immediately after return. A slow encoder cannot retain a bitmap queue.
    void frame(Bitmap image, long timestampNs) {
        if (image == null || !enabled || closed.get() || projection != null ||
                !frameBusy.compareAndSet(false, true)) return;
        Bitmap src = image;
        try {
            if (image.getConfig() != Bitmap.Config.ARGB_8888) src = image.copy(Bitmap.Config.ARGB_8888, false);
            int w = src.getWidth(), h = src.getHeight(), stride = src.getRowBytes();
            if (rgba == null || rgba.capacity() < src.getByteCount())
                rgba = ByteBuffer.allocateDirect(src.getByteCount());
            rgba.clear();
            src.copyPixelsToBuffer(rgba);
            rgba.rewind();
            run(() -> {
                try {
                    if (!enabled || !attached) return;
                    JavaI420Buffer yuv = JavaI420Buffer.allocate(w, h);
                    VideoFrame frame = new VideoFrame(yuv, 0, timestampNs);
                    try {
                        YuvHelper.ABGRToI420(rgba, stride, yuv.getDataY(), yuv.getStrideY(),
                                yuv.getDataU(), yuv.getStrideU(), yuv.getDataV(), yuv.getStrideV(), w, h);
                        video.getCapturerObserver().onFrameCaptured(frame);
                        videoFrames++;
                    } finally { frame.release(); }
                } finally { frameBusy.set(false); }
            });
        } catch (RuntimeException e) {
            frameBusy.set(false);
            fail("无法读取测试区图像");
        } finally { if (src != null && src != image) src.recycle(); }
    }

    /** PCM16 LE, 16 kHz mono, normally 640 bytes per 20 ms. Never used in microphone mode. */
    void pcm(byte[] pcm16le) {
        if (videoOnly || microphone || !enabled || closed.get() || pcm16le == null || pcm16le.length == 0) return;
        input.add(pcm16le);
    }

    private final class PcmInput {
        private final ArrayDeque<byte[]> queue = new ArrayDeque<>();
        private int head, queued;
        private long next;
        private final byte[] silence = new byte[320];
        private final byte[] live = new byte[320];
        private long supplied;
        private boolean nonzero;
        private int micBlocks;
        synchronized void add(byte[] bytes) {
            if (!enabled || closed.get()) return;
            if (bytes.length % 2 != 0 || bytes.length > RATE * 20 - queued) {
                fail("PCM 格式错误或音频积压"); return;
            }
            queue.addLast(bytes.clone());
            queued += bytes.length;
        }
        synchronized void clear() { queue.clear(); head = queued = 0; }

        // The ADM requests 10 ms blocks. Live input uses the device clock, while
        // sample playback and silence need an explicit monotonic clock.
        long fill(ByteBuffer buffer, int format, int channels, int rate, int bytesRead, long timestamp) {
            buffer.clear();
            if (buffer.capacity() != silence.length || rate != RATE || channels != 1 ||
                    format != AudioFormat.ENCODING_PCM_16BIT) {
                while (buffer.hasRemaining()) buffer.put((byte)0);
                buffer.rewind();
                fail("音频设备未提供 16 kHz 单声道格式");
                return System.nanoTime();
            }
            AudioRecord mic = recorder;
            if (microphone && enabled && !closed.get() && mic != null) {
                int offset = 0;
                try {
                    while (offset < live.length && enabled && !closed.get()) {
                        int n = mic.read(live, offset, live.length - offset, AudioRecord.READ_BLOCKING);
                        if (n <= 0) break;
                        offset += n;
                    }
                    if (enabled && !closed.get() && offset == live.length) {
                        buffer.put(live);
                        buffer.rewind();
                        supplied += offset;
                        if (!nonzero) for (byte sample : live) {
                            if (sample != 0) { nonzero = true; break; }
                        }
                        if (++micBlocks == 200) {
                            Log.i(TAG, "mic_nonzero=" + nonzero);
                            micBlocks = 0;
                            nonzero = false;
                        }
                        return System.nanoTime();
                    }
                } catch (RuntimeException ignored) {
                    // stop() can interrupt the blocking read during teardown.
                } finally {
                    Arrays.fill(live, (byte)0);
                }
                if (enabled && !closed.get()) fail("麦克风采集中断");
            }
            long now = System.nanoTime();
            if (next == 0 || now - next > 30000000L) next = now;
            while (now < next && !closed.get()) {
                LockSupport.parkNanos(next - now);
                if (Thread.currentThread().isInterrupted()) break;
                now = System.nanoTime();
            }
            long capture = next;
            next += 10000000L;
            synchronized (this) {
                while (enabled && !microphone && !closed.get() && buffer.hasRemaining() && !queue.isEmpty()) {
                    byte[] bytes = queue.peekFirst();
                    int count = Math.min(buffer.remaining(), bytes.length - head);
                    buffer.put(bytes, head, count);
                    head += count;
                    queued -= count;
                    supplied += count;
                    if (head == bytes.length) { queue.removeFirst(); head = 0; }
                }
            }
            // Overwrite every remaining byte even when idle or during cancellation.
            buffer.put(silence, 0, buffer.remaining());
            buffer.rewind();
            return capture;
        }
    }

    private void safely(Runnable release) {
        try { release.run(); }
        catch (RuntimeException e) { Log.w(TAG, "Release: " + e.getClass().getSimpleName()); }
    }

    private void stopProjection() {
        contentVisible = false;
        if (screen != null) {
            if (projected) safely(screen::stopCapture);
            safely(screen::dispose);
            screen = null;
        }
        if (projectionFrames != null) {
            // Also cover a failed start/stop where onCapturerStopped was skipped.
            safely(() -> ThreadUtils.invokeAtFrontUninterruptibly(textures.getHandler(), projectionFrames::clear));
            projectionFrames = null;
        }
        if (textures != null) { safely(textures::dispose); textures = null; }
        if (egl != null) { safely(egl::release); egl = null; }
    }

    void close() {
        if (!closed.compareAndSet(false, true)) return;
        enabled = false;
        input.clear();
        ui.removeCallbacksAndMessages(null);
        worker.removeCallbacksAndMessages(null);
        worker.post(() -> {
            try {
                AudioRecord mic = recorder;
                recorder = null;
                if (mic != null) safely(mic::stop); // unblock the ADM before joining its thread
                if (attached) safely(this::detach);
                stopProjection();
                synchronized (channelLock) {
                    if (channel != null) {
                        safely(channel::unregisterObserver);
                        safely(channel::close);
                        safely(channel::dispose);
                        channel = null;
                    }
                }
                if (peer != null) safely(peer::dispose);
                if (videoTrack != null) safely(videoTrack::dispose);
                if (audioTrack != null) safely(audioTrack::dispose);
                if (video != null) safely(video::dispose);
                if (audio != null) safely(audio::dispose);
                if (factory != null) safely(factory::dispose);
                if (adm != null) safely(adm::release);
                if (mic != null) safely(mic::release);
                Log.i(TAG, "Closed bitmap_frames=" + videoFrames + " pcm_ms=" + input.supplied / 32);
            } finally { thread.quitSafely(); }
        });
    }
}
