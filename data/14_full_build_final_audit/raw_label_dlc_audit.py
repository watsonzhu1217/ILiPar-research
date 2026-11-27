"""Read-only raw-last-field versus historical fixed-column label audit.

Streams five raw CSVs and their Round-07 window TSVs in lockstep. Creates only
small summaries and an ignored window mismatch TSV; never reads or writes PNG.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG = ROOT / '11_dataset_builder_pilot' / 'frozen_protocol_v1.json'
CONFIG_SHA = 'c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6'
SOURCES = ('normal', 'dos', 'fuzzy', 'gear', 'rpm')
FIELDS = ('source', 'global_window', 'raw_start_line', 'raw_end_line', 'phase',
          'old_T_count', 'new_T_count', 'old_R_count', 'new_R_count',
          'old_class', 'new_class', 'invalid_label_rows')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def split_for_window(source, n, first, last, cfg):
    spec = cfg['sources'][source]
    if source != 'normal' and n > spec['eligible_complete_windows']:
        tail = cfg['shared_tail']['raw_start_physical_line_inclusive'][source]
        return 'shared_tail_crossing' if (n-1)*27+1 < tail <= n*27 else 'shared_tail'
    if source == 'normal' and n == 1:
        return 'quality_reject'
    if not math.isfinite(first) or not math.isfinite(last):
        return 'timestamp_invalid'
    for cut,mid in zip(spec['snapped_cut_windows'],spec['boundary_midpoint_timestamps']):
        if cut-100 <= n <= cut+100 or (n <= cut and last >= mid-7) or (n > cut and first <= mid+7):
            return 'embargo'
    a,b = spec['snapped_cut_windows']
    return 'train' if n <= a else 'val' if n <= b else 'test'


def parse_line(raw_bytes, source, physical_row):
    fields = next(csv.reader((raw_bytes.decode('utf-8-sig').rstrip('\r\n'),)))
    if source == 'normal':
        if physical_row == 1:
            return {'label':'R', 'fixed':'R', 'dlc':'pseudoheader',
                    'timestamp':float('nan'), 'invalid':False, 'field_count':len(fields)}
        try:
            dlc = int(fields[3]); timestamp = float(fields[1])
            invalid = not 0 <= dlc <= 8 or len(fields) != 12 or not math.isfinite(timestamp)
        except (IndexError, ValueError):
            dlc='invalid';timestamp=float('nan');invalid=True
        return {'label':'R','fixed':'R','dlc':dlc,'timestamp':timestamp,
                'invalid':invalid,'field_count':len(fields)}
    try:
        dlc = int(fields[2]); timestamp = float(fields[0])
        label = fields[-1].strip(); fixed = (fields[11].strip() if len(fields)>11 else '') or 'R'
        invalid = (not 0 <= dlc <= 8 or len(fields) != dlc+4 or
                   label not in ('R','T') or not math.isfinite(timestamp))
    except (IndexError, ValueError):
        dlc='invalid';timestamp=float('nan');label='invalid';fixed='invalid';invalid=True
    return {'label':label,'fixed':fixed,'dlc':dlc,'timestamp':timestamp,
            'invalid':invalid,'field_count':len(fields)}


def audit_source(source, cfg, detail_writer):
    spec = cfg['sources'][source]
    raw_path = ROOT / spec['raw_csv']
    summary = json.loads((ROOT/'07_window_provenance_validation'/f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
    tsv_path = ROOT / summary['manifest']
    if sha(tsv_path) != summary['sha256']['manifest']:
        raise RuntimeError(f'Round-07 TSV hash changed: {source}')
    raw_hash=hashlib.sha256(); started=time.perf_counter()
    cross=Counter();field_counts=Counter();fixed_vs_explicit=Counter()
    phase_windows=Counter();phase_mismatch=Counter();phase_class_flips=Counter()
    old_counts=Counter();new_counts=Counter();invalid_rows=Counter()
    first_examples=[];row_examples=[];raw_rows=0;windows=0
    t=0;r=0;old_t=0;old_r=0;invalid_in_window=0;first_ts=float('nan');last_ts=float('nan')
    with raw_path.open('rb') as rf,tsv_path.open('r',encoding='utf-8',newline='') as tf:
        rows=csv.DictReader(tf,delimiter='\t')
        for raw_bytes in rf:
            raw_rows+=1;raw_hash.update(raw_bytes)
            rec=parse_line(raw_bytes,source,raw_rows)
            cross[f"{rec['dlc']}/{rec['label']}"]+=1
            field_counts[str(rec['field_count'])]+=1
            if rec['invalid']:
                invalid_rows['total']+=1;invalid_in_window+=1
                if len(row_examples)<30:
                    row_examples.append({'source':source,'raw_physical_line':raw_rows,
                                         'dlc':rec['dlc'],'explicit_label':rec['label'],
                                         'field_count':rec['field_count']})
            if rec['label']!=rec['fixed']:
                fixed_vs_explicit[f"{rec['fixed']}->{rec['label']}"]+=1
                if len(row_examples)<30:
                    row_examples.append({'source':source,'raw_physical_line':raw_rows,
                                         'dlc':rec['dlc'],'fixed_column_label':rec['fixed'],
                                         'explicit_label':rec['label'],'field_count':rec['field_count']})
            if raw_rows%27==1:
                first_ts=rec['timestamp']
            if math.isfinite(rec['timestamp']):
                if not math.isfinite(first_ts):first_ts=rec['timestamp']
                last_ts=rec['timestamp']
            t+=rec['label']=='T';r+=rec['label']=='R'
            old_t+=rec['fixed']=='T';old_r+=rec['fixed']=='R'
            if raw_rows%27:continue
            windows+=1
            row=next(rows,None)
            if row is None:raise RuntimeError(f'TSV shorter than raw windows: {source}:{windows}')
            if int(row['global_window'])!=windows or int(row['raw_start_line'])!=(windows-1)*27+1 or int(row['raw_end_line'])!=windows*27:
                raise RuntimeError(f'TSV window identity differs: {source}:{windows}')
            old_tsv_t=int(row['T_count']);old_tsv_r=int(row['R_count'])
            if old_tsv_t!=old_t or old_tsv_r!=old_r:
                raise RuntimeError(f'Round-07 TSV not reproducible by fixed-column rule: {source}:{windows}')
            phase=split_for_window(source,windows,first_ts,last_ts,cfg)
            phase_windows[phase]+=1
            old_class = source if old_tsv_t else 'normal'
            new_class = source if t else 'normal'
            old_counts[f'{phase}/{old_class}']+=1
            new_counts[f'{phase}/{new_class}']+=1
            if old_tsv_t!=t or old_tsv_r!=r:
                phase_mismatch[phase]+=1
                if old_class!=new_class:phase_class_flips[phase]+=1
                detail={'source':source,'global_window':windows,'raw_start_line':(windows-1)*27+1,
                        'raw_end_line':windows*27,'phase':phase,'old_T_count':old_tsv_t,
                        'new_T_count':t,'old_R_count':old_tsv_r,'new_R_count':r,
                        'old_class':old_class,'new_class':new_class,'invalid_label_rows':invalid_in_window}
                detail_writer.writerow(detail)
                if len(first_examples)<50:first_examples.append(detail)
            if invalid_in_window:invalid_rows['complete_windows']+=1
            t=r=old_t=old_r=invalid_in_window=0
            first_ts=last_ts=float('nan')
            if windows%50000==0:
                print(f'{source}: {windows} windows, {time.perf_counter()-started:.1f} s',flush=True)
        if next(rows,None) is not None:raise RuntimeError(f'TSV longer than raw windows: {source}')
    if raw_hash.hexdigest()!=spec['raw_sha256']:
        raise RuntimeError(f'raw CSV SHA differs from frozen config: {source}')
    if raw_rows!=spec['raw_rows']:
        raise RuntimeError(f'raw physical row count differs: {source}')
    if windows!=raw_rows//27:raise RuntimeError('window accounting error')
    return {'source':source,'raw_csv':spec['raw_csv'],'raw_sha256':raw_hash.hexdigest(),
            'window_tsv':summary['manifest'],'window_tsv_sha256':summary['sha256']['manifest'],
            'raw_rows':raw_rows,'complete_windows':windows,'trailing_rows':raw_rows%27,
            'elapsed_seconds':time.perf_counter()-started,
            'dlc_by_explicit_label':dict(sorted(cross.items())),
            'field_count_distribution':dict(sorted(field_counts.items())),
            'fixed_vs_explicit_row_differences':dict(sorted(fixed_vs_explicit.items())),
            'invalid_rows':dict(invalid_rows),'first_row_examples':row_examples,
            'phase_window_counts':dict(phase_windows),'phase_mismatch_windows':dict(phase_mismatch),
            'phase_class_flip_windows':dict(phase_class_flips),
            'old_counts_by_phase_class':dict(sorted(old_counts.items())),
            'new_counts_by_phase_class':dict(sorted(new_counts.items())),
            'first_window_mismatches':first_examples}


def main():
    if sha(CONFIG)!=CONFIG_SHA:raise RuntimeError('Frozen config SHA changed')
    cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    if cfg['protocol_version']!='ILiPar-B-C-v1.0':raise RuntimeError('Wrong protocol version')
    output=HERE/'RAW_LABEL_DLC_CROSS_AUDIT.json'
    detail=HERE/'outputs'/'window_mismatches.tsv'
    if output.exists() or detail.exists():raise FileExistsError('Audit output already exists')
    detail.parent.mkdir(parents=True,exist_ok=True)
    sources={};started=time.perf_counter()
    with detail.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for source in SOURCES:
            sources[source]=audit_source(source,cfg,writer)
            f.flush();os.fsync(f.fileno())
            print(f'{source}: {sum(sources[source]["phase_mismatch_windows"].values())} mismatched windows',flush=True)
    revised=Counter();original=Counter();frozen=Counter()
    for source,result in sources.items():
        for key,n in result['new_counts_by_phase_class'].items():
            phase,cls=key.split('/')
            if phase in ('train','val','test'):revised[f'{phase}/{cls}']+=n
        for key,n in result['old_counts_by_phase_class'].items():
            phase,cls=key.split('/')
            if phase in ('train','val','test'):original[f'{phase}/{cls}']+=n
    for phase,classes in cfg['expected_total_counts'].items():
        if phase in ('train','val','test'):
            for cls,n in classes.items():frozen[f'{phase}/{cls}']=n
    all_keys=sorted(set(revised)|set(original)|set(frozen))
    per_source_expected_delta={}
    per_source_old_delta={}
    for source,scan in sources.items():
        new=scan['new_counts_by_phase_class'];old=scan['old_counts_by_phase_class']
        expected={f'{phase}/{cls}':n for phase,classes in cfg['sources'][source]['expected_counts'].items()
                  for cls,n in classes.items()}
        keys=sorted(set(expected)|{k for k in new if k.split('/')[0] in cfg['sources'][source]['expected_counts']}
                    |{k for k in old if k.split('/')[0] in cfg['sources'][source]['expected_counts']})
        per_source_expected_delta[source]={k:new.get(k,0)-expected.get(k,0) for k in keys}
        per_source_old_delta[source]={k:old.get(k,0)-expected.get(k,0) for k in keys}
    mismatch_total=sum(sum(v['phase_mismatch_windows'].values()) for v in sources.values())
    result={'status':'LABEL_MISMATCH_FOUND' if mismatch_total else 'CONSISTENT',
            'protocol_version':cfg['protocol_version'],'config_sha256':CONFIG_SHA,
            'scan_scope':'all five raw CSV files and all five complete-window TSVs',
            'elapsed_seconds':time.perf_counter()-started,'sources':sources,
            'total_mismatch_windows':mismatch_total,
            'original_total_counts':{k:original[k] for k in all_keys},
            'revised_total_counts':{k:revised[k] for k in all_keys},
            'frozen_expected_total_counts':{k:frozen[k] for k in all_keys},
            'revised_minus_frozen':{k:revised[k]-frozen[k] for k in all_keys},
            'per_source_revised_minus_expected_counts':per_source_expected_delta,
            'per_source_old_minus_expected_counts':per_source_old_delta,
            'detail_path':str(detail.relative_to(ROOT)).replace('\\','/'),
            'detail_sha256':sha(detail),'detail_bytes':detail.stat().st_size}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'mismatch_windows':mismatch_total,
                      'elapsed_seconds':result['elapsed_seconds'],'detail_sha256':result['detail_sha256']},indent=2))

if __name__=='__main__':main()
