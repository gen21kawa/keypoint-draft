"""Desktop picker contracts without requiring a desktop during the test run."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from keypoint_draft import native_folder as native


class NativeFolderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.start = Path(tmp.name).resolve() / "Images ' & $(test) 測試"
        self.start.mkdir()
        self.picked = self.start / "Trial #2"
        self.picked.mkdir()
        self.run = self.enterContext(patch.object(native.subprocess, "run"))

    def reply(self, *, status=0, output=b"", error=b""):
        self.run.return_value = subprocess.CompletedProcess([], status, output, error)

    def test_mac_selection_cancel_and_failure(self):
        with patch.object(native.sys, "platform", "darwin"):
            self.reply(output=os.fsencode(self.picked) + b"/\n")
            self.assertEqual(native.choose_native_folder(str(self.start)), str(self.picked))
            command = self.run.call_args.args[0]
            self.assertEqual(command[:2], ["/usr/bin/osascript", "-e"])
            self.assertNotIn(str(self.start), command[2])
            self.assertIn("on error number -128", command[2])
            self.assertEqual(command[-1], str(self.start))
            self.reply(output=b"\n")
            self.assertIsNone(native.choose_native_folder())
            self.reply(status=1, error=b"not authorized (-1743)")
            with self.assertRaises(native.NativePickerUnavailable):
                native.choose_native_folder()

    def test_windows_unicode_and_sta(self):
        with patch.object(native.sys, "platform", "win32"):
            self.reply(output=str(self.picked).encode("utf-8"))
            self.assertEqual(native.choose_native_folder(str(self.start)), str(self.picked))
            command = self.run.call_args.args[0]
            self.assertTrue(command[0].endswith("powershell.exe"))
            self.assertIn("-STA", command)
            self.assertNotIn(str(self.start), command)
            self.assertIn("FolderBrowserDialog", command[-1])
            self.assertEqual(self.run.call_args.kwargs["env"]["KEYPOINT_DRAFT_PICKER_START"], str(self.start))
            self.reply()
            self.assertIsNone(native.choose_native_folder())

    def test_linux_tool_preference_and_cancel(self):
        for desktop, tool in (("GNOME", "zenity"), ("KDE:PLASMA", "kdialog")):
            with self.subTest(desktop=desktop), patch.object(native.sys, "platform", "linux"), patch.dict(
                os.environ, XDG_CURRENT_DESKTOP=desktop, WAYLAND_DISPLAY="wayland-0",
            ), patch.object(native.shutil, "which", side_effect=lambda name: "/usr/bin/" + name):
                self.reply(output=os.fsencode(self.picked) + b"\n")
                self.assertEqual(native.choose_native_folder(str(self.start)), str(self.picked))
                command = self.run.call_args.args[0]
                self.assertEqual(command[0], "/usr/bin/" + tool)
                self.assertIn("--directory" if tool == "zenity" else "--getexistingdirectory", command)
                self.reply(status=1)
                self.assertIsNone(native.choose_native_folder(str(self.start)))
                self.reply(status=1, error=b"Gtk-WARNING: cannot open display")
                with self.assertRaises(native.NativePickerUnavailable):
                    native.choose_native_folder()

    def test_native_video_file_pickers(self):
        video = self.start / "clip.mov"
        video.touch()
        for system in ("darwin", "win32", "linux"):
            with self.subTest(system=system), patch.object(native.sys, "platform", system), patch.dict(
                os.environ, DISPLAY=":0", XDG_CURRENT_DESKTOP="GNOME",
            ), patch.object(native.shutil, "which", return_value="/usr/bin/zenity"):
                self.reply(output=os.fsencode(video) + b"\n")
                self.assertEqual(native.choose_native_video(str(video)), str(video))
                command = self.run.call_args.args[0]
                if system == "darwin":
                    self.assertEqual(command[-2:], [str(self.start), "video"])
                    self.assertIn("choose file", command[2])
                elif system == "win32":
                    self.assertIn("OpenFileDialog", command[-1])
                    self.assertEqual(self.run.call_args.kwargs["env"]["KEYPOINT_DRAFT_PICKER_KIND"], "video")
                else:
                    self.assertNotIn("--directory", command)

    def test_headless_and_missing_tools(self):
        with patch.object(native.sys, "platform", "linux"), patch.dict(os.environ, DISPLAY="", WAYLAND_DISPLAY=""):
            with self.assertRaises(native.NativePickerUnavailable):
                native.choose_native_folder()
            with patch.dict(os.environ, DISPLAY=":0"), patch.object(native.shutil, "which", return_value=None):
                with self.assertRaises(native.NativePickerUnavailable):
                    native.choose_native_folder()
        self.run.assert_not_called()

    def test_missing_executable_and_invalid_results(self):
        with patch.object(native.sys, "platform", "darwin"):
            self.run.side_effect = FileNotFoundError()
            with self.assertRaises(native.NativePickerUnavailable):
                native.choose_native_folder()
            self.run.side_effect = None
            for output in (b"relative-path\n", os.fsencode(self.start / "missing") + b"\n"):
                with self.subTest(output=output):
                    self.reply(output=output)
                    with self.assertRaises(native.NativePickerUnavailable):
                        native.choose_native_folder()

    @unittest.skipIf(os.name == "nt", "Windows disallows newlines in folder names")
    def test_preserve_path_whitespace(self):
        directory = self.start / "ends with a newline\n"
        directory.mkdir()
        with patch.object(native.sys, "platform", "linux"), patch.dict(os.environ, DISPLAY=":0"), patch.object(
            native.shutil, "which", return_value="/usr/bin/zenity",
        ):
            self.reply(output=os.fsencode(directory) + b"\n")
            self.assertEqual(native.choose_native_folder(), str(directory))
