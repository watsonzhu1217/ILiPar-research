"""Strict CUDA resource worker over one real Train batch, no optimizer."""
import argparse,json,sys,traceback,math
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/"18_independent_training_pipeline"),str(ROOT/"20_training_protocol_hardening")]
import torch
from pipeline.data_io import inspect_frozen_dataset,make_loader
from pipeline.model_factory import registry
from r20.reproducibility import seed_strict,record_environment
from r21.guards import git_guard,assert_new_output
from r21.resource_probe import measure_one
def main():
    p=argparse.ArgumentParser();p.add_argument("--source-sha",required=True);p.add_argument("--run-id",required=True);a=p.parse_args()
    git_guard(a.source_sha);inspect_frozen_dataset(hash_manifest=True)
    run=HERE/"outputs"/a.run_id;assert_new_output(run);run.mkdir(parents=True)
    seed_strict(20261128,device="cuda:0")
    loader=make_loader("train",batch_size=32,shuffle=True,num_workers=0,pin_memory=False,
                       generator=torch.Generator().manual_seed(20261128))
    batch=next(iter(loader));del loader
    report={"status":"INCOMPLETE","results":[],"official_optimizer_steps":0,"test_pixels_read":False,
            "environment":record_environment(20261128,{"workers":0,"batch_size":32},"fp32"),
            "step_counts_per_epoch":{str(b):math.ceil(308995/b) for b in (8,16,32)},"time_estimate_role":"EXTRAPOLATION_ONLY"}
    for name in registry():
        for size in (8,16,32):
            try:report["results"].append(measure_one(name,batch,size))
            except torch.cuda.OutOfMemoryError as exc:
                report["results"].append({"model":name,"batch_size":size,"status":"OOM","error":str(exc)})
                torch.cuda.empty_cache();break
            except Exception as exc:
                report["results"].append({"model":name,"batch_size":size,"status":"FAIL","error":str(exc),"traceback":traceback.format_exc()})
                break
    report["status"]="PASS" if len(report["results"])==33 and all(x["status"]=="PASS" for x in report["results"]) else "FAIL"
    (run/"resource_results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":report["status"],"settings":len(report["results"])}))
    return 0 if report["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
