"""Run the original release checks on Python 3.10 or newer."""
import sys, runpy, hashlib
from pathlib import Path
if sys.version_info < (3,11):
    def file_digest(f, name):
        return hashlib.new(name, f.read())
    hashlib.file_digest=file_digest
runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/audit_release.py"),run_name="__main__")
