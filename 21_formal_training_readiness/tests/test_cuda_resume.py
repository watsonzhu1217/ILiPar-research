import ast,sys,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
from r21.cuda_resume import config
class ResumeTests(unittest.TestCase):
    def test_synthetic_only_config(self):
        c=config("a"*40);self.assertFalse(c["training_authorized"]);self.assertEqual(c["dataset_run_id"],"SYNTHETIC")
        self.assertEqual(c["device"],"cuda:0");self.assertEqual(c["max_epochs"],2)
    def test_parent_launcher_has_no_top_level_torch_import(self):
        tree=ast.parse((HERE/"scripts/run_cuda_resume_probe.py").read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(n,ast.Import) and any(a.name=="torch" for a in n.names) for n in tree.body))
if __name__=="__main__":unittest.main()
