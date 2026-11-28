"""Torch-free launcher for bounded official model preflight."""
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/"20_training_protocol_hardening")]
from r20.launcher import launch
from r21.guards import git_guard,assert_new_output
def main():
    p=argparse.ArgumentParser();p.add_argument("--source-sha",required=True);p.add_argument("--run-id",required=True);a=p.parse_args()
    git_guard(a.source_sha);run=HERE/"outputs"/a.run_id;assert_new_output(run)
    command=[sys.executable,"-B",str(HERE/"scripts/official_model_worker.py"),"--source-sha",a.source_sha,"--output",str(run/"results.json")]
    result=launch(command,{"CUBLAS_WORKSPACE_CONFIG":":4096:8","PYTHONHASHSEED":"20261128"},run,
                  required_outputs=("results.json",),timeout_seconds=240,cwd=ROOT)
    print(json.dumps({"status":result["status"],"native_returncode":result["native_returncode"],"run":str(run)}))
    return result["launcher_exit_code"]
if __name__=="__main__":raise SystemExit(main())
