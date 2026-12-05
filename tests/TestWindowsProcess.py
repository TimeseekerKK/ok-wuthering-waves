import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.name == "nt", "Windows process image names")
class TestWindowsProcess(unittest.TestCase):
    def test_named_host_preserves_interpreter_arguments_and_exit_status(self):
        probe = """
import json, psutil, sys
from pathlib import Path
from src.windows_process import use_command_process

use_command_process()
Path(sys.argv[1]).write_text(json.dumps([
    psutil.Process().exe(), sys.executable, sys.prefix, sys.flags.utf8_mode, sys.argv[2]
]))
sys.exit(23)
"""
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "process.json"
            for name in ("python.exe", "pythonw.exe"):
                with self.subTest(interpreter=name):
                    interpreter = Path(sys.executable).with_name(name)
                    process = subprocess.run(
                        [str(interpreter), "-X", "utf8", "-c", probe, str(report), "参数 A"],
                        cwd=Path(__file__).resolve().parents[1], timeout=20,
                    )
                    self.assertEqual(process.returncode, 23)
                    image, executable, prefix, utf8, arg = json.loads(report.read_text())
                    self.assertEqual(Path(image).name, "Command.exe")
                    self.assertEqual(Path(executable), interpreter)
                    self.assertEqual(Path(prefix), Path(sys.prefix))
                    self.assertEqual((utf8, arg), (1, "参数 A"))
                    self.assertFalse(Path(image).exists())
                    report.unlink()
