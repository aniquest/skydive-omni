package studio.dive;

import java.util.regex.Pattern;

/** Identify a libwebrtc IPv4 mapping in a single callback or the full local SDP. */
final class IceOffer {
    private IceOffer() {}
    private static final Pattern MAPPED = Pattern.compile(
            "(?im)^(?:a=)?candidate:\\S+\\h+1\\h+udp\\h+\\d+\\h+" +
            "(?!0\\.0\\.0\\.0\\h)(?:[0-9]{1,3}\\.){3}[0-9]{1,3}\\h+[1-9]\\d{0,4}\\h+typ\\h+srflx(?:\\h|$)");
    static boolean hasMappedUdp4(String sdp) {
        return sdp != null && MAPPED.matcher(sdp).find();
    }
}
