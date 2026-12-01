"""Independent v1.0 split and pixel verifier; does not call the builder decision."""
import csv
import hashlib
import json
import itertools
from collections import Counter
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
CFG=ROOT/'11_dataset_builder_pilot'/'frozen_protocol_v1.json'
SOURCES=('normal','dos','fuzzy','gear','rpm')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def independent_split(source,window,first,last,config):
    spec=config['sources'][source]
    if window>spec['eligible_complete_windows']:return 'excluded_tail'
    if source=='normal' and window==1:return 'quality_reject'
    for cut,mid in zip(spec['snapped_cut_windows'],spec['boundary_midpoint_timestamps']):
        left_window=(cut-100<=window<=cut)
        right_window=(cut<window<=cut+100)
        left_time=window<=cut and last>=mid-7.0
        right_time=window>cut and first<=mid+7.0
        if left_window or right_window or left_time or right_time:return 'embargo'
    a,b=spec['snapped_cut_windows']
    if window<=a:return 'train'
    if window<=b:return 'val'
    return 'test'

def independent_record(raw,source,row):
    f=next(csv.reader((raw.decode('utf-8-sig').rstrip('\r\n'),)))
    if source=='normal':
        if row==1 or len(f)!=12:raise ValueError('normal pseudoheader/malformed')
        ts=f[1];can=int(f[2]);dlc=int(f[3]);label='R';valid=f[4:4+dlc]
        if any(x.strip() and float(x)!=0 for x in f[4+dlc:12]):raise ValueError('invalid normal padding')
        numbers=[]
        for token in valid:
            number=float(token)
            if not number.is_integer():raise ValueError('noninteger normal valid byte')
            numbers.append(int(number))
    else:
        ts=f[0];can=int(f[1],16);dlc=int(f[2]);label=f[-1].strip()
        if label not in ('R','T') or len(f)!=dlc+4:raise ValueError('attack label/payload malformed')
        numbers=[int(x,16) for x in f[3:-1]]
    if not 0<=can<=2047 or not 0<=dlc<=8 or len(numbers)!=dlc or any(not 0<=x<=255 for x in numbers):
        raise ValueError('ID/DLC/byte range')
    return ts,label,dlc,bytes([can*255//2047]+numbers+[0]*(8-dlc)),[int(i<dlc) for i in range(8)]

def verify_metadata(item,records,start):
    """Recompute every provenance field from raw CSV records, never builder masks."""
    expected={'raw_physical_rows':list(range(start,start+27)),
              'DLC_values':[r[2] for r in records],
              'valid_byte_masks':[r[4] for r in records],
              'T_count':sum(r[1]=='T' for r in records),
              'R_count':sum(r[1]=='R' for r in records),
              'short_DLC_count':sum(r[2]<8 for r in records)}
    for key,want in expected.items():
        if item.get(key)!=want:raise RuntimeError(f'{key} mismatch')
    if expected['T_count']+expected['R_count']!=27:raise RuntimeError('invalid window label count')

def require_protocol_version(item,config):
    if item.get('protocol_version')!=config['protocol_version']:
        raise RuntimeError('per-image protocol_version missing or differs from frozen config')

def assert_cell_quotas(actual,expected):
    if actual!=expected:raise RuntimeError('per-cell quota mismatch')

def strict_manifest(path):
    with Path(path).open(encoding='utf-8') as f:
        for lineno,line in enumerate(f,1):
            if not line.strip():raise RuntimeError(f'blank JSONL record at {lineno}')
            try:item=json.loads(line)
            except json.JSONDecodeError as e:raise RuntimeError(f'invalid JSONL record at {lineno}') from e
            if not isinstance(item,dict):raise RuntimeError(f'non-object JSONL record at {lineno}')
            yield item

def iter_expected_full_windows(config, source_counts):
    """Stream all eligible raw windows; TSV and builder decisions are never consulted."""
    for source in SOURCES:
        spec=config['sources'][source]
        with (ROOT/spec['raw_csv']).open('rb') as raw:
            for n in range(1,spec['eligible_complete_windows']+1):
                window=[raw.readline() for _ in range(27)]
                if any(not line for line in window):raise RuntimeError(f'raw window missing: {source}:{n}')
                # Only timestamps and labels are needed for excluded windows.
                rows=[next(csv.reader((line.decode('utf-8-sig').rstrip('\r\n'),))) for line in window]
                if source=='normal':
                    labels=['R']*27
                    first_text=rows[1][1] if n==1 else rows[0][1]
                    last_text=rows[-1][1]
                else:
                    labels=[r[-1].strip() for r in rows]
                    if any(label not in ('R','T') for label in labels):
                        raise RuntimeError(f'invalid raw label: {source}:{n}')
                    first_text=rows[0][0];last_text=rows[-1][0]
                split=independent_split(source,n,float(first_text),float(last_text),config)
                cls=source if 'T' in labels else 'normal'
                source_counts[source][(split,cls)]+=1
                if split not in ('train','val','test'):continue
                start=(n-1)*27+1
                # Selected windows undergo complete independent parsing, even before pixel recheck.
                records=[independent_record(line,source,start+i) for i,line in enumerate(window)]
                if sum(r[1]=='T' for r in records)!=labels.count('T'):
                    raise RuntimeError(f'raw label parsing differs: {source}:{n}')
                yield {'protocol_version':config['protocol_version'],'source':source,
                       'global_window':n,'identity':f'{source}:{n}:raw-{start}-{start+26}',
                       'raw_start_line':start,'raw_end_line':start+26,
                       'split':split,'class':cls,'raw_csv':spec['raw_csv'],
                       'raw_sha256':spec['raw_sha256']}

def verify_full_coverage(manifest,config):
    source_counts={source:Counter() for source in SOURCES}
    delta=Counter();matched=actual_count=expected_count=0;seen=set();previous=None
    fields=('protocol_version','source','global_window','identity','raw_start_line',
            'raw_end_line','split','class','raw_csv','raw_sha256')
    actual_iter=strict_manifest(manifest)
    for expected,actual in itertools.zip_longest(iter_expected_full_windows(config,source_counts),actual_iter):
        if expected is not None:expected_count+=1
        if actual is not None:
            actual_count+=1
            identity=actual.get('identity')
            if identity in seen:delta['duplicate']+=1
            seen.add(identity)
            key=(actual.get('source'),actual.get('global_window'))
            if previous is not None:
                try:
                    if (SOURCES.index(key[0]),key[1]) < (SOURCES.index(previous[0]),previous[1]):
                        delta['order_error']+=1
                except (ValueError,TypeError):delta['order_error']+=1
            previous=key
        if expected is None:delta['extra']+=1;continue
        if actual is None:delta['missing']+=1;continue
        if any(actual.get(field)!=expected[field] for field in fields):
            delta['identity_replacement']+=1
        else:matched+=1
    for source in SOURCES:
        spec=config['sources'][source]
        frozen={(split,cls):n for split,classes in spec['expected_counts'].items() for cls,n in classes.items()}
        if dict(source_counts[source])!=frozen:
            raise RuntimeError(f'source expected_counts mismatch: {source}')
    global_counts=Counter()
    for counter in source_counts.values():
        for (split,cls),n in counter.items():
            if split in ('train','val','test'):global_counts[(split,cls)]+=n
    frozen_global={(split,cls):n for split,classes in config['expected_total_counts'].items()
                   if split in ('train','val','test') for cls,n in classes.items()}
    if dict(global_counts)!=frozen_global:raise RuntimeError('global expected_total_counts mismatch')
    if sum(delta.values()):raise RuntimeError(f'full manifest coverage mismatch: {dict(delta)}')
    return {'expected_windows':expected_count,'manifest_records':actual_count,'exact_matches':matched,
            'missing':0,'duplicate':0,'extra':0,'identity_replacement':0,'order_error':0,
            'source_counts':{s:{f'{a}/{b}':n for (a,b),n in sorted(c.items())}
                             for s,c in source_counts.items()},
            'global_counts':{f'{a}/{b}':n for (a,b),n in sorted(global_counts.items())}}

def verify_run(run_dir,require_complete=False):
    run_dir=Path(run_dir)
    config=json.loads(CFG.read_text(encoding='utf-8'))
    meta=json.loads((run_dir/'run_meta.json').read_text(encoding='utf-8'))
    if meta['config_sha256']!=sha(CFG):raise RuntimeError('config changed')
    if meta.get('protocol_version')!=config['protocol_version']:
        raise RuntimeError('run_meta protocol_version missing or differs')
    for source in SOURCES:
        summary=json.loads((ROOT/'07_window_provenance_validation'/f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
        tsv=ROOT/summary['manifest']
        if sha(tsv)!=summary['sha256']['manifest'] or meta['preflight']['tsv_sha256'][source]!=summary['sha256']['manifest']:
            raise RuntimeError(f'window TSV identity changed: {source}')
        if meta['mode']=='full' and sha(ROOT/config['sources'][source]['raw_csv'])!=config['sources'][source]['raw_sha256']:
            raise RuntimeError(f'raw input SHA changed before expected-window scan: {source}')
    if require_complete and meta['mode']!='full':raise RuntimeError('bounded run cannot be full COMPLETE')
    manifest=run_dir/'manifest.jsonl'
    coverage=verify_full_coverage(manifest,config) if meta['mode']=='full' else None
    counts=Counter();verified=0;short=0
    with manifest.open(encoding='utf-8'):
      items=strict_manifest(manifest)
      item=next(items,None)
      for source in SOURCES:
        if item is None:break
        if item['source']!=source:continue
        path=ROOT/config['sources'][source]['raw_csv']
        if sha(path)!=config['sources'][source]['raw_sha256']:raise RuntimeError('raw input SHA changed')
        with path.open('rb') as f:
            line=0;previous_window=0
            while item is not None and item['source']==source:
                require_protocol_version(item,config)
                n=item['global_window'];start=(n-1)*27+1
                if n<=previous_window or item['identity']!=f'{source}:{n}:raw-{start}-{start+26}':
                    raise RuntimeError('duplicate/out-of-order identity')
                previous_window=n
                if item['raw_start_line']!=start or item['raw_end_line']!=start+26:raise RuntimeError('row interval')
                spec=config['sources'][source]
                if item.get('raw_csv')!=spec['raw_csv'] or item.get('raw_sha256')!=spec['raw_sha256']:
                    raise RuntimeError('raw source identity mismatch')
                while line<start-1:
                    if not f.readline():raise RuntimeError('early raw EOF')
                    line+=1
                records=[]
                for _ in range(27):
                    raw=f.readline();line+=1
                    if not raw:raise RuntimeError('incomplete raw window')
                    records.append(independent_record(raw,source,line))
                first=float(records[0][0]);last=float(records[-1][0])
                split=independent_split(source,n,first,last,config)
                cls=source if any(r[1]=='T' for r in records) else 'normal'
                if split!=item['split'] or cls!=item['class'] or split not in ('train','val','test'):
                    raise RuntimeError('split/class mismatch')
                if item.get('first_timestamp')!=records[0][0] or item.get('last_timestamp')!=records[-1][0]:
                    raise RuntimeError('timestamp mismatch')
                if item.get('png_rel')!=f'images/{split}/{cls}/{source}_{n}.png':
                    raise RuntimeError('PNG path identity mismatch')
                verify_metadata(item,records,start)
                data=b''.join(r[3] for r in records)
                path_png=run_dir/item['png_rel']
                if sha(path_png)!=item['png_sha256'] or hashlib.sha256(data).hexdigest()!=item['pixel_sha256']:
                    raise RuntimeError('PNG/pixel hash mismatch')
                with Image.open(path_png) as im:
                    if im.mode!='RGB' or im.size!=(9,9) or im.tobytes()!=data:
                        raise RuntimeError('pixel roundtrip differs')
                counts[(split,cls)]+=1;verified+=1
                short+=any(r[2]<8 for r in records)
                item=next(items,None)
      if item is not None:raise RuntimeError('manifest source order or unknown source')
    if verified!=meta['target_images']:raise RuntimeError('not all images present')
    if meta['mode']=='full':
        expected={f'{split}/{cls}':n for split,classes in config['expected_total_counts'].items()
                  if split in ('train','val','test') for cls,n in classes.items()}
    elif meta['mode']=='bounded':
        per_cell=meta['per_cell']
        if not isinstance(per_cell,int) or not 5<=per_cell<=100 or per_cell%5:
            raise RuntimeError('invalid bounded quota')
        expected={f'{split}/{cls}':per_cell for split in ('train','val','test')
                  for cls in ('normal','dos','fuzzy','gear','rpm')}
    else:raise RuntimeError('unknown run mode')
    if meta['preflight'].get('expected_cell_counts')!=expected:
        raise RuntimeError('planned per-cell quotas differ from frozen config')
    actual={f'{split}/{cls}':counts[(split,cls)] for split in ('train','val','test')
            for cls in ('normal','dos','fuzzy','gear','rpm')}
    assert_cell_quotas(actual,expected)
    if sum(1 for _ in run_dir.rglob('*.png'))!=verified:raise RuntimeError('PNG count mismatch')
    return {'verified_images':verified,'counts':{f'{a}/{b}':n for (a,b),n in sorted(counts.items())},
            'full_coverage':coverage,
            'short_DLC_images':short,'expected_cell_counts':expected,
            'metadata_verified_for_all_images':True,'manifest_sha256':sha(manifest),
            'all_pixels_labels_splits_exact':True,'complete_target_met':verified==meta['target_images']}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('run_id');a=p.parse_args()
    if not a.run_id.replace('_','').replace('-','').isalnum():raise SystemExit('unsafe run id')
    print(json.dumps(verify_run(Path(__file__).resolve().parent/'outputs'/a.run_id),indent=2))
