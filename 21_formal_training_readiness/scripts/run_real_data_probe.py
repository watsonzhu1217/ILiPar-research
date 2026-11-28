"""Read frozen manifest metadata and only the fixed five Train plus five Val PNGs."""
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]; ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/"18_independent_training_pipeline")]
from r21.guards import git_guard,assert_new_output
from r21.official_preflight import fixed_batches
from pipeline.data_io import inspect_frozen_dataset

def main():
    p=argparse.ArgumentParser();p.add_argument("--source-sha",required=True);p.add_argument("--run-id",required=True);a=p.parse_args()
    git_guard(a.source_sha)
    identity=inspect_frozen_dataset(hash_manifest=True)
    batches=fixed_batches(ROOT/"19_training_chain_validation/reports/fixed_sample_manifest.json")
    run=HERE/"outputs"/a.run_id;assert_new_output(run);run.mkdir(parents=True)
    result={"status":"PASS","source_sha":a.source_sha,"dataset_identity":identity,
            "fixed_samples":{s:{"count":len(v[1]),"shape":list(v[0].shape),"dtype":str(v[0].dtype),
                                    "labels":v[1].tolist(),"range":[float(v[0].min()),float(v[0].max())]} for s,v in batches.items()},
            "test_pixels_read":False}
    (run/"real_data_probe.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"PASS","manifest_sha256":identity["manifest_sha256"],"test_pixels_read":False}))
if __name__=="__main__":main()
