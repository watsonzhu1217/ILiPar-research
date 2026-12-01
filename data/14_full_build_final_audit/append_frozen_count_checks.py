"""Add source-wise frozen-count comparisons to an existing read-only scan summary.

This touches only this round's small JSON, avoiding a second 923 MB raw scan.
"""
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
audit=HERE/'RAW_LABEL_DLC_CROSS_AUDIT.json'
cfg=json.loads((ROOT/'11_dataset_builder_pilot'/'frozen_protocol_v1.json').read_text(encoding='utf-8'))
result=json.loads(audit.read_text(encoding='utf-8'))
if 'per_source_revised_minus_expected_counts' in result:
    raise RuntimeError('count comparisons already present')
new_delta={};old_delta={}
for source,scan in result['sources'].items():
    new=scan['new_counts_by_phase_class'];old=scan['old_counts_by_phase_class']
    frozen={f'{phase}/{cls}':n for phase,classes in cfg['sources'][source]['expected_counts'].items()
            for cls,n in classes.items()}
    phases=set(cfg['sources'][source]['expected_counts'])
    keys=sorted(set(frozen)|{k for k in new if k.split('/')[0] in phases}
                |{k for k in old if k.split('/')[0] in phases})
    new_delta[source]={k:new.get(k,0)-frozen.get(k,0) for k in keys}
    old_delta[source]={k:old.get(k,0)-frozen.get(k,0) for k in keys}
result['per_source_revised_minus_expected_counts']=new_delta
result['per_source_old_minus_expected_counts']=old_delta
tmp=audit.with_suffix('.json.tmp')
if tmp.exists():raise FileExistsError(tmp)
tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
os.replace(tmp,audit)
print('source cells checked:',sum(map(len,new_delta.values())))
print('nonzero revised deltas:',sum(n!=0 for x in new_delta.values() for n in x.values()))
