"""Safely finalize an interrupted bounded run only after independent full recheck."""
import argparse
import json
import time
from pathlib import Path
import stream_build as build
from independent_verify import verify_run,sha

HERE=Path(__file__).resolve().parent
def main(run_id):
    if not run_id.replace('_','').replace('-','').isalnum():raise ValueError('unsafe run id')
    run=HERE/'outputs'/run_id
    if not (run/'INCOMPLETE').exists() or (run/'BOUNDED_COMPLETE.json').exists() or (run/'COMPLETE.json').exists():
        raise RuntimeError('not an incomplete bounded run')
    meta=json.loads((run/'run_meta.json').read_text(encoding='utf-8'))
    if meta['mode']!='bounded' or not (run/'failure.json').exists():raise RuntimeError('not a failed bounded run')
    started=time.perf_counter()
    verified=verify_run(run)
    count=sum(1 for _ in run.rglob('*.png'))
    if verified['counts']!=meta['preflight']['expected_cell_counts']:
        raise RuntimeError('recovery per-cell quotas differ from plan')
    if not verified['complete_target_met'] or count!=meta['target_images']:
        raise RuntimeError('partial run is incomplete; cannot finalize')
    result={'status':'recovered_after_independent_verification','run_id':run_id,
            'target_images':meta['target_images'],'png_count':count,
            'manifest_sha256':verified['manifest_sha256'],'verified':verified,
            'reverification_seconds':time.perf_counter()-started,
            'reverification_peak_working_set_bytes':build.peak_working_set_bytes(),
            'previous_failure_sha256':sha(run/'failure.json')}
    verification=run/'verification.json'
    if verification.exists():raise FileExistsError(verification)
    verification.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    build.completion_marker(run,'bounded',count,verified['manifest_sha256'],sha(verification))
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_id');main(p.parse_args().run_id)
