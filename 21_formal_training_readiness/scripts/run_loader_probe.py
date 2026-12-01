"""Bounded real Train/Val make_loader check; never instantiate a Test loader."""
import argparse,json,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/"18_independent_training_pipeline"),str(ROOT/"20_training_protocol_hardening")]
import torch
from torch.utils.data import RandomSampler,SequentialSampler
from pipeline.data_io import make_loader,inspect_frozen_dataset
from r20.reproducibility import seed_worker
from r21.guards import git_guard,assert_new_output

def main():
    p=argparse.ArgumentParser();p.add_argument("--source-sha",required=True);p.add_argument("--run-id",required=True);a=p.parse_args()
    git_guard(a.source_sha);inspect_frozen_dataset(hash_manifest=True)
    run=HERE/"outputs"/a.run_id;assert_new_output(run);run.mkdir(parents=True)
    report={"status":"INCOMPLETE","measurements":[],"test_pixels_read":False,"batch_size":16,"batches_per_setting":2}
    try:
        for workers in (0,2,4):
            for split in ("train","val"):
                generator=torch.Generator().manual_seed(20261128)
                loader=make_loader(split,batch_size=16,shuffle=split=="train",num_workers=workers,
                                   pin_memory=False,generator=generator,worker_init_fn=seed_worker if workers else None)
                sampler=loader.sampler
                if (split=="train" and not isinstance(sampler,RandomSampler)) or (split=="val" and not isinstance(sampler,SequentialSampler)):
                    raise ValueError("Sampler mismatch")
                it=iter(loader);times=[]
                for _ in range(2):
                    t=time.perf_counter(); images,labels=next(it);times.append(time.perf_counter()-t)
                    if (tuple(images.shape)!=(16,3,9,9) or images.dtype!=torch.float32 or
                        labels.dtype!=torch.long or not bool(torch.isfinite(images).all()) or
                        int(labels.min())<0 or int(labels.max())>4):raise ValueError("Batch contract mismatch")
                del it,loader
                report["measurements"].append({"workers":workers,"split":split,"batch_size":16,
                                               "first_batch_seconds":times[0],"second_batch_seconds":times[1],
                                               "sampler":type(sampler).__name__,"status":"PASS"})
        report["status"]="PASS"
    except Exception as exc:
        report.update(status="FAIL",error=str(exc),traceback=traceback.format_exc())
    (run/"loader_results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":report["status"],"settings_passed":len(report["measurements"])}))
    return 0 if report["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
