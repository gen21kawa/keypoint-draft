"""Open local desktop dialogs for image folders and video files."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


class NativePickerUnavailable(RuntimeError):
    """The desktop picker could not be used on this computer."""


_UNAVAILABLE = "The system folder chooser is unavailable. Browse folders in the editor instead."
_TITLE = "Choose an image folder for Keypoint Draft"
_VIDEO_TITLE = "Choose a video for Keypoint Draft"

# The path is passed as an osascript argument, separate from the script source.
_MAC_PICKER = """
on run argv
    set startFolder to (POSIX file (item 1 of argv)) as alias
    activate
    try
        if (count of argv) > 1 then
            set chosen to choose file with prompt "Choose a video for Keypoint Draft" default location startFolder
        else
            set chosen to choose folder with prompt "Choose an image folder for Keypoint Draft" default location startFolder
        end if
    on error number -128
        return ""
    end try
    return POSIX path of chosen
end run
"""

_WINDOWS_PICKER = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$owner = New-Object System.Windows.Forms.Form
$video = $env:KEYPOINT_DRAFT_PICKER_KIND -eq 'video'
if ($video) {
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.Title = 'Choose a video for Keypoint Draft'
    $dialog.InitialDirectory = $env:KEYPOINT_DRAFT_PICKER_START
} else {
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.Description = 'Choose an image folder for Keypoint Draft'
    $dialog.SelectedPath = $env:KEYPOINT_DRAFT_PICKER_START
}
try {
    $owner.ShowInTaskbar = $false
    $owner.Opacity = 0
    $owner.TopMost = $true
    $owner.Show()
    $owner.Activate()
    if ($dialog.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
        if ($video) { [Console]::Write($dialog.FileName) } else { [Console]::Write($dialog.SelectedPath) }
    }
} finally {
    $dialog.Dispose()
    $owner.Dispose()
}
"""


def _choose(command, *, env=None, linux=False, video=False):
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise NativePickerUnavailable(_UNAVAILABLE) from exc

    if linux and result.returncode == 1:
        # GTK can also exit 1 when a display variable points to an unavailable server.
        if any(message in result.stderr.lower() for message in (b"open display", b"connect to display")):
            raise NativePickerUnavailable(_UNAVAILABLE)
        return None
    if result.returncode:
        raise NativePickerUnavailable(_UNAVAILABLE)
    raw = result.stdout.removesuffix(b"\n")
    if not raw:
        return None
    try:
        chosen = Path(raw.decode("utf-8")) if sys.platform == "win32" else Path(os.fsdecode(raw))
        if chosen.is_absolute() and (chosen.is_file() if video else chosen.is_dir()):
            return str(chosen)
    except (ValueError, OSError):
        pass
    raise NativePickerUnavailable("The selected path is inaccessible. Choose another location.")


def choose_native_folder(initial: str | None = None) -> str | None:
    return _native_picker(initial, video=False)


def choose_native_video(initial: str | None = None) -> str | None:
    return _native_picker(initial, video=True)


def _native_picker(initial, *, video):
    """Return the selected local path, or None when the user cancels."""
    title = _VIDEO_TITLE if video else _TITLE
    try:
        default = Path.home()
    except RuntimeError:
        default = Path.cwd()
    try:
        start = Path(initial).expanduser().resolve() if initial else default
        if video and start.is_file():
            start = start.parent
        if not start.is_dir():
            start = default
    except (ValueError, OSError, RuntimeError):
        start = default

    if sys.platform == "darwin":
        return _choose(["/usr/bin/osascript", "-e", _MAC_PICKER, str(start)] + (["video"] if video else []), video=video)
    if sys.platform == "win32":
        system_root = Path(os.environ.get("SystemRoot", "C:\\Windows"))
        shell = system_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        return _choose([str(shell), "-NoProfile", "-NonInteractive", "-STA", "-Command", _WINDOWS_PICKER],
                       env={**os.environ, "KEYPOINT_DRAFT_PICKER_START": str(start),
                            "KEYPOINT_DRAFT_PICKER_KIND": "video" if video else "folder"}, video=video)
    if sys.platform.startswith("linux") and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        desktop = os.getenv("XDG_CURRENT_DESKTOP", "").upper().split(":")
        preferred = ("kdialog", "zenity") if "KDE" in desktop else ("zenity", "kdialog")
        for name in preferred:
            program = shutil.which(name)
            if program:
                if name == "zenity":
                    command = [program, "--file-selection", "--title", title, "--filename", os.path.join(str(start), "")]
                    if not video:
                        command.append("--directory")
                else:
                    command = [program, "--title", title, "--getopenfilename" if video else "--getexistingdirectory", str(start)]
                return _choose(command, linux=True, video=video)
    raise NativePickerUnavailable(_UNAVAILABLE)
