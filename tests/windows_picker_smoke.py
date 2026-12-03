"""Open the installed Windows folder picker and cancel its dialog from the test process."""

import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from keypoint_draft.native_folder import choose_native_folder


user32 = ctypes.WinDLL("user32", use_last_error=True)
WindowCallback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def api(name, result, *arguments):
    function = getattr(user32, name)
    function.restype = result
    function.argtypes = arguments
    return function


enumerate_windows = api("EnumWindows", wintypes.BOOL, WindowCallback, wintypes.LPARAM)
owner_thread = api("GetWindowThreadProcessId", wintypes.DWORD, wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
get_class = api("GetClassNameW", ctypes.c_int, wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
is_visible = api("IsWindowVisible", wintypes.BOOL, wintypes.HWND)
get_item = api("GetDlgItem", wintypes.HWND, wintypes.HWND, ctypes.c_int)
post = api("PostMessageW", wintypes.BOOL, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

IDCANCEL = 2
WM_COMMAND = 0x0111
WM_CLOSE = 0x0010
BM_CLICK = 0x00F5


def picker_window(process_id, observed):
    matches = []

    @WindowCallback
    def inspect(window, _unused):
        owner = wintypes.DWORD()
        owner_thread(window, ctypes.byref(owner))
        if owner.value == process_id:
            name = ctypes.create_unicode_buffer(256)
            get_class(window, name, len(name))
            visible = bool(is_visible(window))
            button = get_item(window, IDCANCEL)
            observed.add((name.value, visible, bool(button)))
            if visible and name.value == "#32770" and button:
                matches.append((window, button))
        return True

    if not enumerate_windows(inspect, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return matches[0] if matches else None


def run_and_cancel(command, *, capture_output, **options):
    if not capture_output:
        raise AssertionError("Expected a picker with captured stdout and stderr.")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options) as child:
        observed = set()
        found_at = None
        next_action = 0
        # A native modal loop may not dispatch a WinForms timer. Observe it from this process.
        actions = ((0, WM_COMMAND), (2, BM_CLICK), (4, WM_CLOSE))
        deadline = time.monotonic() + 40
        try:
            while child.poll() is None and time.monotonic() < deadline:
                dialog = picker_window(child.pid, observed)
                if dialog:
                    now = time.monotonic()
                    if found_at is None:
                        found_at = now
                        print(f"Located the folder dialog and Cancel button for picker PID {child.pid}.", flush=True)
                    if next_action < len(actions) and now - found_at >= actions[next_action][0]:
                        window, button = dialog
                        message = actions[next_action][1]
                        target = button if message == BM_CLICK else window
                        if not post(target, message, IDCANCEL if message == WM_COMMAND else 0,
                                    button if message == WM_COMMAND else 0):
                            raise ctypes.WinError(ctypes.get_last_error())
                        next_action += 1
                time.sleep(0.1)
            if child.poll() is None:
                raise AssertionError(f"Picker PID {child.pid} timed out. Its window classes, visibility and "
                                     f"Cancel-button presence were {sorted(observed)!r}.")
            out, err = child.communicate()
            if found_at is None or child.returncode:
                raise AssertionError(f"Picker exited with code {child.returncode}. Observed {sorted(observed)!r}. "
                                     f"{err.decode(errors='replace')[-1000:]}")
            return subprocess.CompletedProcess(command, child.returncode, out, err)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


if __name__ == "__main__":
    # Preserve the production executable, arguments, STA, hidden console and UTF-8 result parsing.
    with patch("keypoint_draft.native_folder.subprocess.run", side_effect=run_and_cancel):
        if choose_native_folder(str(Path.cwd())) is not None:
            raise AssertionError("Expected cancellation to leave the project unopened.")
    print("Windows folder picker opened and cancelled successfully.")
