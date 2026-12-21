@echo off
title Install KAIN Mobile APK to Phone
cd /d "%~dp0"
echo Checking connected Android device via ADB...
adb devices
echo.
echo Installing KAIN_Mobile.apk ...
adb install -r "KAIN_Mobile.apk"
pause
