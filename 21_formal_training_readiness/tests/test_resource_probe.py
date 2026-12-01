import sys,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
from r21.guards import sha,ROOT
class ResourceTests(unittest.TestCase):
    def test_frozen_config_sha(self):
        self.assertEqual(sha(ROOT/"11_dataset_builder_pilot/frozen_protocol_v1.json"),
                         "c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6")
    def test_step_counts(self):
        self.assertEqual([(308995+n-1)//n for n in (8,16,32)],[38625,19313,9657])
if __name__=="__main__":unittest.main()
