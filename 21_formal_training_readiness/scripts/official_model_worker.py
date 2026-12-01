"""Strict CUDA child, bounded fixed real Train/Val batches, no official optimizer."""
import argparse,json,sys,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/"20_training_protocol_hardening")]
from r20.reproducibility import seed_strict,record_environment
from r21.official_preflight import fixed_batches,probe_model,registry
from r21.guards import git_guard

def main():
    p=argparse.ArgumentParser();p.add_argument("--source-sha",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    git_guard(a.source_sha);seed_strict(20261128,device="cuda:0")
    batches=fixed_batches(ROOT/"19_training_chain_validation/reports/fixed_sample_manifest.json")
    report={"status":"INCOMPLETE","models":[],"official_optimizer_constructed":False,
            "official_optimizer_step_calls":0,"official_checkpoint_created":False,"test_pixels_read":False,
            "environment":record_environment(20261128,{"fixed_train_val_samples":10},"fp32")}
    for name in registry():
        try:report["models"].append({"status":"PASS",**probe_model(name,batches["train"],batches["val"])})
        except Exception as exc:
            report["models"].append({"model":name,"status":"FAIL","error":str(exc),"traceback":traceback.format_exc()})
            break
    report["status"]="PASS" if len(report["models"])==11 and all(x["status"]=="PASS" for x in report["models"]) else "FAIL"
    Path(a.output).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":report["status"],"models":len(report["models"]),"official_optimizer_steps":0}))
    return 0 if report["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
