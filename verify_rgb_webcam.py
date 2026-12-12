#!/usr/bin/env python3
"""Host PC Webcam <-> Coralboard RGB LED verification script (WSL2 + Windows PowerShell)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PS_CAPTURE_TEMPLATE = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$asTaskAction  = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' })[0]
function AwaitOp($op, $type) { $t = $asTaskGeneric.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(); return $t.Result }
function AwaitAct($act) { $t = $asTaskAction.Invoke($null, @($act)); $t.Wait() }

[Windows.Media.Capture.MediaCapture, Windows.Media.Capture, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.MediaCaptureInitializationSettings, Windows.Media.Capture, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.StreamingCaptureMode, Windows.Media.Capture, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.MediaProperties.ImageEncodingProperties, Windows.Media.MediaProperties, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.StorageFolder, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.CreationCollisionOption, Windows.Storage, ContentType=WindowsRuntime] | Out-Null

$mc = New-Object Windows.Media.Capture.MediaCapture
$settings = New-Object Windows.Media.Capture.MediaCaptureInitializationSettings
$settings.StreamingCaptureMode = [Windows.Media.Capture.StreamingCaptureMode]::Video
AwaitAct ($mc.InitializeAsync($settings))
$folder = AwaitOp ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync('__WIN_DIR__')) ([Windows.Storage.StorageFolder])
$file = AwaitOp ($folder.CreateFileAsync('__OUT_NAME__', [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$props = [Windows.Media.MediaProperties.ImageEncodingProperties]::CreateJpeg()
AwaitAct ($mc.CapturePhotoToStorageFileAsync($props, $file))
$mc.Dispose()
Write-Output 'CAPTURED_OK'
"""

PS_EXE = os.environ.get(
    "CORAL_WIN_POWERSHELL",
    "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
)
WIN_TMP_DIR = Path(os.environ.get("CORAL_WIN_TMP_DIR", "/mnt/c/Windows/Temp"))
WIN_TMP_WIN_PATH = os.environ.get("CORAL_WIN_TMP_WIN_PATH", r"C:\Windows\Temp")


def set_board_led(color: str, hold_seconds: float = 20.0) -> dict:
    py_one_liner = (
        f"import json,urllib.request; "
        f"d=json.dumps(dict(led='{color}',hold_seconds={hold_seconds})).encode(); "
        f"req=urllib.request.Request('http://127.0.0.1:8090/api/control',data=d,headers=dict([('Content-Type','application/json')])); "
        f"print(urllib.request.urlopen(req,timeout=5).read().decode())"
    )
    out = subprocess.check_output(
        ["adb", "shell", f'python3 -c "{py_one_liner}"'],
        stdin=subprocess.DEVNULL,
        timeout=15,
    ).decode("utf-8", "ignore")
    return json.loads(out.strip())


def capture_webcam(dest_path: Path) -> None:
    tmp_jpg_name = f"_coral_verify_{os.getpid()}.jpg"
    tmp_ps_name = f"_coral_verify_{os.getpid()}.ps1"
    win_ps = WIN_TMP_DIR / tmp_ps_name
    win_jpg = WIN_TMP_DIR / tmp_jpg_name
    ps_body = (
        PS_CAPTURE_TEMPLATE
        .replace("__WIN_DIR__", WIN_TMP_WIN_PATH)
        .replace("__OUT_NAME__", tmp_jpg_name)
    )
    win_ps.write_text(ps_body, encoding="utf-8")
    try:
        res = subprocess.run(
            [PS_EXE, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", f"{WIN_TMP_WIN_PATH}\\{tmp_ps_name}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=25,
        )
        if "CAPTURED_OK" not in res.stdout or not win_jpg.exists():
            raise RuntimeError(f"Webcam capture failed: {res.stdout} {res.stderr}")
        shutil.move(str(win_jpg), str(dest_path))
    finally:
        for p in (win_ps, win_jpg):
            try:
                p.unlink()
            except OSError:
                pass


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./webcam_verify")
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for color in ("red", "green", "blue"):
            st = set_board_led(color, hold_seconds=20.0)
            led = st["hat"]["led"]
            print(f"[BOARD] Set LED -> {led['color']} (R={led['r']} G={led['g']} B={led['b']})", flush=True)
            time.sleep(0.6)
            out_img = out_dir / f"webcam_led_{color}.jpg"
            capture_webcam(out_img)
            print(f"[WEBCAM] Captured -> {out_img} ({out_img.stat().st_size} bytes)", flush=True)
    finally:
        set_board_led("auto", hold_seconds=0.0)
        print("[BOARD] Restored LED to auto mode", flush=True)


if __name__ == "__main__":
    main()
