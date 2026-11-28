"""Torch-free parent; all three synthetic CUDA phases are separate native processes."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]; ROOT=HERE.parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/"20_training_protocol_hardening"))
from r20.launcher import launch  # noqa: E402
from r21.guards import git_guard,assert_new_output  # noqa: E402

def equal(a,b):
    import torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return isinstance(b,type(a)) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def main():
    p=argparse.ArgumentParser();p.add_argument("--source-sha",required=True);p.add_argument("--run-id",required=True);a=p.parse_args()
    git_guard(a.source_sha)
    run=HERE/"outputs"/a.run_id;assert_new_output(run);run.mkdir(parents=True)
    env={"CUBLAS_WORKSPACE_CONFIG":":4096:8","PYTHONHASHSEED":"20261128"}
    launches={}
    for phase,work in (("continuous","continuous"),("interrupt","interrupted"),("resume","interrupted")):
        command=[sys.executable,"-B",str(HERE/"r21/cuda_resume.py"),phase,"--source-sha",a.source_sha,
                 "--work",str(run/work),"--result",str(run/f"launch_{phase}/result.json")]
        launches[phase]=launch(command,env,run/f"launch_{phase}",required_outputs=("result.json",),timeout_seconds=120,cwd=ROOT)
        if launches[phase]["status"]!="PASS":
            (run/"failure_summary.json").write_text(json.dumps({"status":"FAIL","phase":phase,"launches":launches},indent=2),encoding="utf-8")
            raise RuntimeError(f"CUDA phase {phase} failed with native code {launches[phase]['native_returncode']}")
    import torch
    from r20.checkpoint import load_checkpoint
    from r21.cuda_resume import config
    from r20.trainer import _identity
    cfg=config(a.source_sha);identity=_identity(cfg)
    records=[json.loads((run/w/"epoch2.json").read_text(encoding="utf-8")) for w in ("continuous","interrupted")]
    states=[load_checkpoint(run/w/"epoch2.pth",identity,r["checkpoint_sha256"]) for w,r in zip(("continuous","interrupted"),records)]
    keys=("model_state_dict","optimizer_state_dict","scheduler_state_dict","rng_state","early_stopping","identity","training_config")
    checks={key:equal(states[0][key],states[1][key]) for key in keys}
    checks.update({"epoch2_order":records[0]["order"]==records[1]["order"],
                   "epoch2_train_loss":records[0]["train_loss"]==records[1]["train_loss"],
                   "epoch2_val_loss":records[0]["val_loss"]==records[1]["val_loss"],
                   "epoch2_lr":records[0]["lr"]==records[1]["lr"]})
    result={"status":"PASS" if all(checks.values()) else "FAIL","source_sha":a.source_sha,"checks":checks,
            "launches":{k:{"native_returncode":v["native_returncode"],"status":v["status"]} for k,v in launches.items()},
            "synthetic_optimizer_steps_total":20,"official_optimizer_steps":0,"test_pixels_read":False,
            "environment":json.loads((run/"launch_continuous/result.json").read_text(encoding="utf-8"))["environment"]}
    (run/"cuda_resume_equivalence.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":result["status"],"checks":checks}))
    if result["status"]!="PASS":raise SystemExit(1)
if __name__=="__main__":main()
