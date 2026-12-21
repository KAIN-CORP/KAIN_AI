"""Build a real signed KAIN_Mobile.apk using local Android SDK 34 + JDK 17."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDK = Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk"
BUILD_TOOLS = SDK / "build-tools" / "34.0.0"
PLATFORM_JAR = SDK / "platforms" / "android-34" / "android.jar"

AAPT2 = BUILD_TOOLS / "aapt2.exe"
D8 = BUILD_TOOLS / "d8.bat"
ZIPALIGN = BUILD_TOOLS / "zipalign.exe"
APKSIGNER = BUILD_TOOLS / "apksigner.bat"

LOGO_SRC = Path(r"d:\KAIN CORP\MyAI\assets\kain_logo.png")
RES_DIR = HERE / "res" / "mipmap-xxxhdpi"
BUILD = HERE / "build"
GEN = BUILD / "gen"
OBJ = BUILD / "obj"
RES_DIR.mkdir(parents=True, exist_ok=True)
if BUILD.exists():
    shutil.rmtree(BUILD)
GEN.mkdir(parents=True, exist_ok=True)
OBJ.mkdir(parents=True, exist_ok=True)

if LOGO_SRC.exists():
    shutil.copy2(LOGO_SRC, RES_DIR / "ic_launcher.png")


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")


# 1. Compile resources with aapt2
compiled_zip = BUILD / "res.zip"
run([str(AAPT2), "compile", "--dir", str(HERE / "res"), "-o", str(compiled_zip)])

# 2. Link APK & generate R.java
unaligned_apk = BUILD / "unaligned.apk"
run([
    str(AAPT2), "link",
    "-o", str(unaligned_apk),
    "-I", str(PLATFORM_JAR),
    "--manifest", str(HERE / "AndroidManifest.xml"),
    "--java", str(GEN),
    str(compiled_zip),
])

# 3. Compile Java sources (JDK 17 targeting Java 8 bytecode for d8)
java_files = [str(p) for p in (HERE / "src").rglob("*.java")] + [str(p) for p in GEN.rglob("*.java")]
run(["javac", "--release", "8", "-cp", str(PLATFORM_JAR), "-d", str(OBJ), *java_files])

# 4. Convert .class to classes.dex with d8
class_files = [str(p) for p in OBJ.rglob("*.class")]
run([str(D8), "--lib", str(PLATFORM_JAR), "--output", str(BUILD), *class_files])

# 5. Add classes.dex into unaligned.apk
import zipfile
with zipfile.ZipFile(unaligned_apk, "a") as zf:
    zf.write(BUILD / "classes.dex", "classes.dex")

# 6. Zipalign
aligned_apk = BUILD / "aligned.apk"
run([str(ZIPALIGN), "-f", "4", str(unaligned_apk), str(aligned_apk)])

# 7. Generate debug keystore if needed & sign APK
keystore = HERE / "kain_debug.keystore"
if not keystore.exists():
    run([
        "keytool", "-genkeypair", "-v",
        "-keystore", str(keystore),
        "-alias", "kain",
        "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000",
        "-storepass", "kain1234", "-keypass", "kain1234",
        "-dname", "CN=KAIN, OU=Mobile, O=KAIN, L=Local, S=Local, C=US",
    ])

final_apk = HERE / "KAIN_Mobile.apk"
run([
    str(APKSIGNER), "sign",
    "--ks", str(keystore),
    "--ks-pass", "pass:kain1234",
    "--key-pass", "pass:kain1234",
    "--out", str(final_apk),
    str(aligned_apk),
])

# 8. Verify signature
run([str(APKSIGNER), "verify", str(final_apk)])
print("APK_BUILT_OK:", final_apk, final_apk.stat().st_size, "bytes")
