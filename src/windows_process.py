"""Launch the Windows application in a named CPython host."""

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROCESS_IMAGE_NAME = "47892.exe"


def use_command_process():
    if os.name != "nt":
        return

    kernel = ctypes.windll.kernel32
    image = ctypes.create_unicode_buffer(32768)
    if not kernel.GetModuleFileNameW(None, image, len(image)):
        raise ctypes.WinError()
    interpreter = Path(image.value)
    if interpreter.name.casefold() == PROCESS_IMAGE_NAME.casefold():
        # Keep multiprocessing and updater restarts on the original interpreter.
        if original := os.environ.pop("OK_WW_BASE_EXECUTABLE", None):
            sys._base_executable = original
            dll_directory = os.environ.pop("OK_WW_DLL_DIRECTORY")
            if not kernel.SetDllDirectoryW(dll_directory or None):
                raise ctypes.WinError()
        return

    # A venv's python.exe is a redirector. Copy the running image so the
    # process that actually creates the window has the requested filename.
    # Keep executable files inside the installation's trust boundary, including
    # when the launcher starts this application with administrator rights.
    cache = Path(__file__).resolve().parent / "__pycache__"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix="ok-ww-") as directory:
        host = Path(directory) / PROCESS_IMAGE_NAME
        shutil.copyfile(interpreter, host)
        previous_directory = ctypes.create_unicode_buffer(32768)
        kernel.GetDllDirectoryW(len(previous_directory), previous_directory)
        env = {
            **os.environ,
            "__PYVENV_LAUNCHER__": sys.executable,
            "OK_WW_BASE_EXECUTABLE": sys._base_executable,
            "OK_WW_DLL_DIRECTORY": previous_directory.value,
        }
        # Windows inherits this search directory when loading the host's
        # Python DLL. Leave PATH and the application's working directory intact.
        if not kernel.SetDllDirectoryW(str(interpreter.parent)):
            raise ctypes.WinError()
        try:
            status = subprocess.call(
                [sys.executable, *sys.orig_argv[1:]], executable=host, env=env
            )
        finally:
            kernel.SetDllDirectoryW(previous_directory.value or None)
    raise SystemExit(status)
