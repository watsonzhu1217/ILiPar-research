"""Round 21 CPU tests; no CUDA, real image, or formal training work."""
import unittest
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
if __name__=="__main__":
    suite=unittest.defaultTestLoader.discover(str(HERE/"tests"),pattern="test_*.py")
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
