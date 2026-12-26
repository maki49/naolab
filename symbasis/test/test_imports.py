"""Check the SA package independently of workflow imports."""
from pathlib import Path
import subprocess
import sys
import unittest


class PackageImports(unittest.TestCase):
    def test_without_ao(self):
        # Workflow tests may have already loaded both packages in this process.
        code = """
import importlib
import pkgutil
import sys

sys.modules["ao"] = None
import symbasis

for module in pkgutil.walk_packages(symbasis.__path__, symbasis.__name__ + "."):
    if not module.name.startswith("symbasis.test"):
        importlib.import_module(module.name)
"""
        subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], check=True)
