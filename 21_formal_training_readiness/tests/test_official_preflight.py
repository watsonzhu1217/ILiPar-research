import sys,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
from r21.official_preflight import exact_state_equal,registry
import torch
class OfficialTests(unittest.TestCase):
    def test_registry_and_modes(self):
        models=registry();self.assertEqual(len(models),11)
        self.assertEqual({n for n,s in models.items() if s["temporal_modes"]},
                         {"STPar","ISTPar_100","ISTPar_075","ISTPar_050","CANet"})
    def test_state_includes_buffers(self):
        net=torch.nn.BatchNorm2d(3);before={k:v.clone() for k,v in net.state_dict().items()}
        net.train()(torch.randn(2,3,9,9));self.assertFalse(exact_state_equal(before,net.state_dict()))
        net.load_state_dict(before,strict=True);self.assertTrue(exact_state_equal(before,net.state_dict()))
if __name__=="__main__":unittest.main()
