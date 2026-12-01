import sys,unittest,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
from r21.guards import ROOT,REGISTRY,MANIFEST,PROTOCOL,verify_identity,formal_training_gate,assert_new_output,sha
import json,subprocess

class GuardTests(unittest.TestCase):
    def base(self):
        model=json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]["DWPar"]
        return {"training_authorized":False,"git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                "model_name":"DWPar","model_source_sha256":model["source_sha256"],"temporal_order_mode":None,
                "seed":20261128,"training_parameters":{"batch_size":16},"protocol_sha256":PROTOCOL,"manifest_sha256":MANIFEST,
                "test_pixel_access":False}
    def test_valid_identity_still_denies_training(self):
        c=self.base();self.assertIsInstance(verify_identity(c),dict)
        with self.assertRaises(PermissionError):formal_training_gate(c)
        with self.assertRaises(PermissionError):formal_training_gate(c,authorization_record={"fake":True},cli_confirmation=True)
    def test_forged_authorization_denied(self):
        c=self.base();c["training_authorized"]=True
        with self.assertRaises(PermissionError):formal_training_gate(c)
    def test_git_identity_missing_or_wrong(self):
        c=self.base();c.pop("git_commit")
        with self.assertRaises(ValueError):verify_identity(c)
        c=self.base();c["git_commit"]="0"*40
        with self.assertRaises(ValueError):verify_identity(c)
    def test_data_model_and_temporal_rejection(self):
        for key,value in (("protocol_sha256","0"*64),("manifest_sha256","0"*64),
                          ("model_name","unknown"),("model_source_sha256","0"*64),
                          ("temporal_order_mode","correct")):
            with self.subTest(key=key):
                c=self.base();c[key]=value
                with self.assertRaises(ValueError):verify_identity(c)
    def test_test_access_denied(self):
        c=self.base();c["test_pixel_access"]=True
        with self.assertRaises(PermissionError):verify_identity(c)
        c=self.base();c["split"]="test"
        with self.assertRaises(PermissionError):verify_identity(c)
    def test_existing_output_and_missing_cli_denied(self):
        c=self.base()
        with self.assertRaises(PermissionError):formal_training_gate(c,authorization_record={"x":1},cli_confirmation=False)
        with self.assertRaises(FileExistsError):assert_new_output(HERE)
        with self.assertRaises(FileExistsError):assert_new_output(HERE/"outputs") if (HERE/"outputs").exists() else assert_new_output(HERE)

if __name__=="__main__":unittest.main()
