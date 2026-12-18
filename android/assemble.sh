#!/usr/bin/env bash
# Standalone build from stock Android SDK tools and the pinned, vendored WebRTC AAR.
set -euo pipefail
cd "$(dirname "$0")"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
BT="$SDK/build-tools/${BUILD_TOOLS:-35.0.0}"
API="$SDK/platforms/android-36/android.jar"
if [[ -d '/Applications/Android Studio.app/Contents/jbr/Contents/Home' && -z "${JAVA_HOME:-}" ]]; then
  export JAVA_HOME='/Applications/Android Studio.app/Contents/jbr/Contents/Home'
fi
if [[ -n "${JAVA_HOME:-}" ]]; then export PATH="$JAVA_HOME/bin:$PATH"; fi
out="$PWD/build"
mkdir -p "$out"
tmp=$(mktemp -d "$out/run.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
main="$PWD/app/src/main"
rtc="$PWD/app/libs/android-150.7871.10.aar"
sha256=a7fce0bd117e52e7dcf5f89a8a706ff4b7c03fb54f496fb404a03f87b215e343
if command -v sha256sum >/dev/null; then
  echo "$sha256  $rtc" | sha256sum -c -
else
  echo "$sha256  $rtc" | shasum -a 256 -c -
fi
mkdir -p "$tmp"/{gen,classes,dex}
unzip -p "$rtc" classes.jar > "$tmp/rtc.jar"
"$BT/aapt2" compile --dir "$main/res" -o "$tmp/res.zip"
"$BT/aapt2" link -o "$tmp/base.apk" -I "$API" --manifest "$main/AndroidManifest.xml" --java "$tmp/gen" --min-sdk-version 28 --target-sdk-version 36 --version-code 17 --version-name 0.9.3 -A "$main/assets" -0 zip "$tmp/res.zip"
find "$main/java" "$tmp/gen" -name '*.java' | sed 's/^/"/;s/$/"/' > "$tmp/files"
javac -source 8 -target 8 -encoding UTF-8 -Xlint:-options -bootclasspath "$API:$BT/core-lambda-stubs.jar" -classpath "$tmp/rtc.jar" -d "$tmp/classes" @"$tmp/files"
jar cf "$tmp/app.jar" -C "$tmp/classes" .
"$BT/d8" --min-api 28 --lib "$API" --output "$tmp/dex" "$tmp/app.jar" "$tmp/rtc.jar"
(cd "$tmp/dex"; zip -q "$tmp/base.apk" classes*.dex)
for abi in arm64-v8a x86_64; do
  mkdir -p "$tmp/lib/$abi"
  unzip -p "$rtc" "jni/$abi/libjingle_peerconnection_so.so" > "$tmp/lib/$abi/libjingle_peerconnection_so.so"
done
(cd "$tmp"; zip -qr base.apk lib -i '*.so')
"$BT/zipalign" -f -P 16 4 "$tmp/base.apk" "$tmp/align.apk"
key="${DIVE_KEYSTORE:-$out/debug.keystore}"
if [[ ! -f "$key" ]]; then
  keytool -genkeypair -keystore "$key" -alias androiddebugkey -storepass android -keypass android -keyalg RSA -keysize 2048 -validity 3650 -dname 'CN=Dive Local Debug'
fi
"$BT/apksigner" sign --ks "$key" --ks-pass pass:android --out "$out/Dive.apk" "$tmp/align.apk"
"$BT/apksigner" verify --verbose "$out/Dive.apk"
ls -lh "$out/Dive.apk"
