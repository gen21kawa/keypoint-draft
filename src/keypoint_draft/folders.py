"""Directory navigation for the local image-folder chooser."""

import os
import sys
from pathlib import Path


def _locations(home):
    locations = [{"name": "Home", "path": str(home)}]
    if os.name == "nt":
        if hasattr(os, "listdrives"):
            drives = os.listdrives()
        else:
            # Python 3.11 predates os.listdrives. Enumerate mounted drives without probing each one.
            import ctypes
            from string import ascii_uppercase

            mask = ctypes.windll.kernel32.GetLogicalDrives()
            drives = [f"{letter}:\\" for index, letter in enumerate(ascii_uppercase) if mask & (1 << index)]
        locations.extend({"name": drive, "path": drive} for drive in drives)
    else:
        locations.append({"name": "File system", "path": "/"})
        if sys.platform == "darwin" and os.access("/Volumes", os.R_OK | os.X_OK):
            locations.append({"name": "Volumes", "path": "/Volumes"})
    return locations


def list_folders(requested=None, *, video=False):
    home = Path.home()
    try:
        directory = Path(requested).expanduser().resolve(strict=True) if requested else home
        folders, videos = [], []
        if video:
            from .video import VIDEO_TYPES
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir():
                        folders.append({"name": entry.name, "path": entry.path})
                    elif video and Path(entry.name).suffix.lower() in VIDEO_TYPES and entry.is_file():
                        videos.append({"name": entry.name, "path": entry.path})
                except OSError:
                    # A child might disappear or be inaccessible while its parent is being listed.
                    continue
    except FileNotFoundError:
        raise ValueError("That folder no longer exists. Choose another folder.") from None
    except NotADirectoryError:
        raise ValueError("Select a folder containing your images.") from None
    except PermissionError:
        raise ValueError("Keypoint Draft does not have permission to read this folder.") from None
    except (RuntimeError, ValueError):
        raise ValueError("The folder path is invalid.") from None
    folders.sort(key=lambda item: (item["name"].casefold(), item["name"]))
    return {
        "path": str(directory),
        "parent": str(directory.parent) if directory.parent != directory else None,
        "home": str(home),
        "folders": folders,
        **({"videos": sorted(videos, key=lambda item: item["name"].casefold())} if video else {}),
        "locations": _locations(home),
    }
