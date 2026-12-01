"""Read-only legacy 1500-image recheck; writes a separate small audit JSON."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'13_full_build_final_gate'/'outputs'/'finalgate_1500_20261126'
OUTPUT=HERE/'LEGACY_1500_READONLY_CHECK.json'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    if OUTPUT.exists():raise FileExistsError(OUTPUT)
    audit=HERE/'RAW_LABEL_DLC_CROSS_AUDIT.json'
    label=json.loads(audit.read_text(encoding='utf-8'))
    if label['status']!='CONSISTENT' or label['total_mismatch_windows']:
        raise RuntimeError('raw label audit not consistent')
    command=[sys.executable,'-B',str(ROOT/'13_full_build_final_gate'/'independent_verify.py'),
             'finalgate_1500_20261126']
    verified=json.loads(subprocess.check_output(command,cwd=ROOT,text=True))
    manifest=RUN/'manifest.jsonl'
    rows=present=0
    with manifest.open(encoding='utf-8') as f:
        for line in f:
            rows+=1;present+='protocol_version' in json.loads(line)
    if rows!=1500 or present or verified['verified_images']!=1500:
        raise RuntimeError('legacy manifest identity changed')
    if verified['manifest_sha256']!=sha(manifest):
        raise RuntimeError('legacy manifest SHA changed')
    result={'audit_type':'read_only_legacy_manifest_recheck',
            'command':r'.\.venv-ilipar-dw\Scripts\python.exe -B .\13_full_build_final_gate\independent_verify.py finalgate_1500_20261126',
            'raw_label_audit_sha256':sha(audit),
            'legacy_manifest_sha256':sha(manifest),'legacy_manifest_rows':rows,
            'per_image_protocol_version_present':present,
            'legacy_schema_verifier_result':verified,
            'status':'legacy 1500-image evidence remains valid; new schema field absent'}
    OUTPUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'manifest_sha256':result['legacy_manifest_sha256']},indent=2))

if __name__=='__main__':main()
