"""Summarize bounded outputs and marker state without generating any images."""
import json
from pathlib import Path
from independent_verify import sha

HERE=Path(__file__).resolve().parent
OUT=HERE/'readiness_summary.json'
def main():
    if OUT.exists():raise FileExistsError(OUT)
    runs={}
    for name in ('fault_30','bounded_1500','bounded_450','memory_20'):
        p=HERE/'outputs'/name
        files=list(p.rglob('*.png'))
        manifest=p/'manifest.jsonl'
        markers={'INCOMPLETE':(p/'INCOMPLETE').exists(),
                 'COMPLETE':(p/'COMPLETE.json').exists(),
                 'BOUNDED_COMPLETE':(p/'BOUNDED_COMPLETE.json').exists()}
        if name=='fault_30':
            if not markers['INCOMPLETE'] or markers['COMPLETE'] or markers['BOUNDED_COMPLETE'] or len(files)!=30:
                raise RuntimeError('fault marker state changed')
        elif not markers['BOUNDED_COMPLETE'] or markers['INCOMPLETE'] or markers['COMPLETE']:
            raise RuntimeError(f'bounded marker state changed: {name}')
        runs[name]={'png_count':len(files),'png_bytes':sum(f.stat().st_size for f in files),
                    'manifest_bytes':manifest.stat().st_size,'manifest_sha256':sha(manifest),
                    'markers':markers,'run_dir':str(p.relative_to(HERE)).replace('\\','/')}
        if (p/'verification.json').exists():
            runs[name]['verification']=json.loads((p/'verification.json').read_text(encoding='utf-8'))
        if (p/'failure.json').exists():
            runs[name]['failure']=json.loads((p/'failure.json').read_text(encoding='utf-8'))
    total=sum(x['png_count'] for x in runs.values())
    if total!=2000 or total>2000:raise RuntimeError('real image budget exceeded')
    primary=runs['bounded_1500']['verification']
    result={'git_baseline':'7f8d88d0b693fd4310c50847b97e1186ca0d06c7',
            'protocol_config_sha256':'c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6',
            'real_png_written_total_including_failed_run':total,
            'primary_images_per_second_end_to_end':primary['images']/primary['elapsed_seconds'],
            'primary_images_per_second_encode_hash_only':primary['images']/primary['encode_and_png_hash_seconds'],
            'primary_png_mean_bytes':runs['bounded_1500']['png_bytes']/1500,
            'primary_manifest_mean_bytes':runs['bounded_1500']['manifest_bytes']/1500,
            'peak_memory_limit':'27.07 MB measured only in 20-image run; 1500-image run predates memory instrumentation',
            'runs':runs}
    with OUT.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('real_png_written_total_including_failed_run',
                      'primary_images_per_second_end_to_end','primary_png_mean_bytes',
                      'primary_manifest_mean_bytes')},indent=2))
if __name__=='__main__':main()
