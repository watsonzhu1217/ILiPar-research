"""Two-epoch CUDA-only tiny synthetic checkpoint worker, invoked in fresh processes."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "20_training_protocol_hardening"))
sys.path.insert(0, str(ROOT / "19_training_chain_validation"))
from r20.synthetic_data import SyntheticTinyNet, make_synthetic_loaders  # noqa: E402
from r20.trainer import train_one_epoch, validate_one_epoch, _checkpoint_payload, _identity, _restore_stop_state  # noqa: E402
from r20.checkpoint import save_checkpoint, load_checkpoint  # noqa: E402
from r20.scheduler import make_scheduler, scheduler_step  # noqa: E402
from r20.reproducibility import seed_strict, restore_rng, record_environment  # noqa: E402
from r19.early_stopping import EarlyStopping  # noqa: E402

SEED=20261128
def config(source_sha):
    return {"status":"PROPOSAL_ONLY","training_authorized":False,"synthetic_only":True,
            "model_name":"SyntheticTinyNet","dataset_run_id":"SYNTHETIC","seed":SEED,
            "batch_size":8,"max_epochs":2,"num_workers":0,"pin_memory":False,
            "class_order":["normal","dos","fuzzy","gear","rpm"],
            "class_to_index":{"normal":0,"dos":1,"fuzzy":2,"gear":3,"rpm":4},
            "selection_metric":"val_macro_f1","device":"cuda:0","precision":"fp32",
            "optimizer":{"name":"Adam","learning_rate":0.001,"weight_decay":0.0},
            "scheduler":{"name":"ReduceLROnPlateau","mode":"max","factor":0.5,"patience":0,"threshold":0.0,"min_lr":1e-6},
            "early_stopping":{"patience":3,"min_delta":0.0},
            "experiment_id":"r21-cuda-synthetic-resume","git_commit":source_sha,
            "test_loader":None,"gradient_clip_norm":None}

def run_phase(phase, source_sha, work):
    cfg=config(source_sha)
    generator=torch.Generator()
    seed_strict(SEED,generator,device="cuda:0")
    torch.cuda.init()
    model=SyntheticTinyNet().to("cuda:0")
    train,val=make_synthetic_loaders(seed=SEED,batch_size=8,generator=generator)
    optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
    scheduler=make_scheduler(optimizer,cfg["scheduler"])
    stop=EarlyStopping(**cfg["early_stopping"])
    identity=_identity(cfg)
    environment=record_environment(SEED,{"num_workers":0,"synthetic_only":True},"fp32")
    start=1
    if phase=="resume":
        record=json.loads((work/"epoch1.json").read_text(encoding="utf-8"))
        saved=load_checkpoint(work/"epoch1.pth",identity,record["checkpoint_sha256"])
        if saved["epoch"]!=1 or saved["checkpoint_kind"]!="last":
            raise ValueError("Wrong resume epoch/kind")
        model.load_state_dict(saved["model_state_dict"],strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        _restore_stop_state(stop,saved["early_stopping"],1)
        restore_rng(saved["rng_state"],generator)
        start=2
    rows=[]
    for epoch in range(start,3 if phase=="continuous" or phase=="resume" else 2):
        tr=train_one_epoch(model,train,torch.nn.CrossEntropyLoss(),optimizer,"cuda:0")
        va=validate_one_epoch(model,val,torch.nn.CrossEntropyLoss(),"cuda:0")
        change=stop.update(va["macro_f1"],epoch)
        scheduler_step(scheduler,va["macro_f1"])
        payload=_checkpoint_payload("last",identity,cfg,model,optimizer,scheduler,epoch,stop,generator)
        ckpt=work/f"epoch{epoch}.pth"
        info=save_checkpoint(ckpt,payload)
        row={"epoch":epoch,"order":tr["order_trace"],"train_loss":tr["mean_loss"],
             "val_loss":va["val_loss"],"lr":optimizer.param_groups[0]["lr"],
             "best_metric":stop.best_score,"best_epoch":stop.best_epoch,
             "early_stopping":change,"checkpoint_sha256":info["sha256"],
             "synthetic_optimizer_steps":5}
        (work/f"epoch{epoch}.json").write_text(json.dumps(row,indent=2)+"\n",encoding="utf-8")
        rows.append(row)
    return {"status":"PASS","phase":phase,"environment":environment,"epochs":rows,
            "synthetic_optimizer_steps":len(rows)*5,"official_optimizer_steps":0,
            "test_pixels_read":False}

def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("continuous","interrupt","resume"))
    p.add_argument("--source-sha",required=True);p.add_argument("--work",required=True)
    p.add_argument("--result",required=True);a=p.parse_args()
    work=Path(a.work); work.mkdir(parents=True,exist_ok=a.phase=="resume")
    result=run_phase(a.phase,a.source_sha,work)
    Path(a.result).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
