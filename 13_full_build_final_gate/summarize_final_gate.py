"""Summarize the one authorized 1500-image final-gate run without creating images."""
import argparse
import json
import platform
import sys
from collections import Counter
from pathlib import Path
import PIL
from independent_verify import sha,verify_run
from measure_allocation import measure

HERE=Path(__file__).resolve().parent

def summarize(run):
    run=Path(run).resolve()
    verified=verify_run(run)
    allocation=measure(run)
    meta=json.loads((run/'run_meta.json').read_text(encoding='utf-8'))
    result=json.loads((run/'verification.json').read_text(encoding='utf-8'))
    marker=json.loads((run/'BOUNDED_COMPLETE.json').read_text(encoding='utf-8'))
    dlc=Counter();source=Counter();short_by_source=Counter()
    valid_zero=invalid_zero=valid_slots=invalid_slots=0
    identities=set()
    with (run/'manifest.jsonl').open(encoding='utf-8') as f:
        for line in f:
            item=json.loads(line);identities.add(item['identity']);source[item['source']]+=1
            if len(item['DLC_values'])!=27 or len(item['valid_byte_masks'])!=27:
                raise RuntimeError('manifest metadata shape mismatch')
            if any(n<8 for n in item['DLC_values']):short_by_source[item['source']]+=1
            from PIL import Image
            with Image.open(run/item['png_rel']) as im:
                pixels=im.tobytes()
            for n,(d,mask) in enumerate(zip(item['DLC_values'],item['valid_byte_masks'])):
                dlc[d]+=1
                if len(mask)!=8:raise RuntimeError('mask shape mismatch')
                for j,m in enumerate(mask):
                    value=pixels[n*9+1+j]
                    if m:
                        valid_slots+=1
                        valid_zero+=value==0
                    else:
                        invalid_slots+=1
                        invalid_zero+=value==0
    if len(identities)!=1500 or sum(source.values())!=1500:raise RuntimeError('sample identity count mismatch')
    if marker['manifest_sha256']!=verified['manifest_sha256'] or marker['verification_sha256']!=sha(run/'verification.json'):
        raise RuntimeError('completion marker hash mismatch')
    if result['peak_working_set_bytes'] is None:raise RuntimeError('builder peak work set unavailable')
    return {'parent_commit':'50778d4685d51e196b73d746d6d154d4dab00a88',
            'commands':{
                'unit_tests':r'.\.venv-ilipar-dw\Scripts\python.exe 13_full_build_final_gate/test_readiness.py',
                'build':r'.\.venv-ilipar-dw\Scripts\python.exe 13_full_build_final_gate/stream_build.py --mode bounded --run-id finalgate_1500_20261126 --per-cell 100',
                'verify':r'.\.venv-ilipar-dw\Scripts\python.exe 13_full_build_final_gate/independent_verify.py finalgate_1500_20261126',
                'allocation':r'.\.venv-ilipar-dw\Scripts\python.exe 13_full_build_final_gate/measure_allocation.py 13_full_build_final_gate/outputs/finalgate_1500_20261126'},
            'environment':{'python':sys.version.split()[0],'platform':platform.platform(),'pillow':PIL.__version__},
            'protocol_config_sha256':sha(HERE.parent/'11_dataset_builder_pilot'/'frozen_protocol_v1.json'),
            'input_sha256':meta['preflight']['raw_sha256'],'window_tsv_sha256':meta['preflight']['tsv_sha256'],
            'run_id':run.name,'status':'BOUNDED_COMPLETE','run_meta_sha256':sha(run/'run_meta.json'),
            'manifest_sha256':verified['manifest_sha256'],
            'verification_sha256':sha(run/'verification.json'),
            'completion_marker_sha256':sha(run/'BOUNDED_COMPLETE.json'),
            'verified':verified,'builder_metrics':{k:v for k,v in result.items() if k!='verification'},
            'allocation':allocation,'source_counts':dict(source),'short_DLC_images_by_source':dict(short_by_source),
            'DLC_record_counts':dict(sorted(dlc.items())),
            'byte_mask_counts':{'valid_slots':valid_slots,'invalid_slots':invalid_slots,
                                'valid_zero_bytes':valid_zero,'invalid_zero_bytes':invalid_zero},
            'unit_tests':json.loads((HERE/'unit_test_results.json').read_text(encoding='utf-8'))}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',default='finalgate_1500_20261126');a=p.parse_args()
    path=HERE/'final_gate_results.json'
    if path.exists():raise FileExistsError(path)
    result=summarize(HERE/'outputs'/a.run_id)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'images':result['verified']['verified_images'],
                      'manifest_sha256':result['manifest_sha256'],'result_path':str(path)},indent=2))
