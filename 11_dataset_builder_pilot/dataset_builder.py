"""Independent v1.0 builder: freeze a tiny plan, then verify raw SHA and emit pilot PNGs.

Historical inputs are read-only. No training, scaler fitting, or full dataset build.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
CFG=HERE/'frozen_protocol_v1.json'
PLAN=HERE/'pilot_selection.json'
OUT=HERE/'outputs'/'v1_pilot'
SOURCES=('normal','dos','fuzzy','gear','rpm')

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def parse_record(raw,source,physical_row):
    fields=next(csv.reader((raw.decode('utf-8-sig').rstrip('\r\n'),)))
    if source=='normal':
        if physical_row==1:raise ValueError('pseudoheader belongs to rejected window')
        if len(fields)!=12:raise ValueError('normal fixed-width record has wrong field count')
        stamp=fields[1];id_text=fields[2];dlc_text=fields[3];data=fields[4:12];label='R';explicit=False
        can_id=int(id_text)
    else:
        if len(fields)<4:raise ValueError('attack record too short')
        stamp=fields[0];id_text=fields[1];dlc_text=fields[2];label=fields[-1].strip();explicit=True
        if label not in ('R','T'):raise ValueError('missing or invalid explicit R/T')
        can_id=int(id_text,16)
        data=fields[3:-1]
    if not 0<=can_id<=2047:raise ValueError(f'CAN ID outside [0,2047]: {can_id}')
    dlc=int(dlc_text)
    if not 0<=dlc<=8:raise ValueError(f'invalid DLC: {dlc}')
    if source=='normal':
        for text in data[dlc:]:
            if text.strip() and float(text)!=0:raise ValueError('nonzero normal byte outside DLC')
        valid=data[:dlc]
    else:
        if len(data)!=dlc:raise ValueError('attack payload length differs from DLC')
        valid=data
    values=[]
    for text in valid:
        value=float(text) if source=='normal' else int(text,16)
        if value!=int(value) or not 0<=value<=255:raise ValueError(f'invalid data byte: {text}')
        values.append(int(value))
    # The fixed scaler maps ID/2047 and byte/255 to uint8 via floor(255*x).
    pixels=(255*can_id//2047,*values,*([0]*(8-dlc)))
    return {'timestamp':stamp,'can_id':can_id,'dlc':dlc,'data_bytes':values,
            'mask':[1]*dlc+[0]*(8-dlc),'label':label,'explicit_label':explicit,
            'pixels':list(pixels),'raw_physical_row':physical_row}

def image_bytes(records):
    if len(records)!=27:raise ValueError('requires exactly 27 records')
    flat=[value for r in records for value in r['pixels']]
    if len(flat)!=243 or any(not 0<=v<=255 for v in flat):raise ValueError('wrong 27x9 image data')
    return bytes(flat)

def decision(source,n,first,last,attack,cfg):
    s=cfg['sources'][source]
    if n>s['eligible_complete_windows']:return 'tail_excluded'
    if source=='normal' and n==1:return 'quality_reject'
    for cut,t in zip(s['snapped_cut_windows'],s['boundary_midpoint_timestamps']):
        if abs(n-cut)<=100 or (n<=cut and last>=t-7) or (n>cut and first<=t+7):return 'embargo'
    cut1,cut2=s['snapped_cut_windows']
    return 'train' if n<=cut1 else 'val' if n<=cut2 else 'test'

def evenly_spaced(items,count):
    if len(items)<count:raise ValueError('fewer candidate windows than requested')
    return [items[i*(len(items)-1)//(count-1)] for i in range(count)]

def make_plan():
    if PLAN.exists():raise FileExistsError(PLAN)
    cfg=json.loads(CFG.read_text(encoding='utf-8'))
    if cfg['protocol_version']!='ILiPar-B-C-v1.0':raise ValueError('wrong protocol')
    selected=[];counts={}
    for source in SOURCES:
        s=cfg['sources'][source]
        buckets=defaultdict(list);actual={sp:Counter() for sp in ('train','val','test','embargo','quality_reject')}
        manifest=ROOT/'07_window_provenance_validation'/'outputs'/f'{source}_windows.tsv'
        with manifest.open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f,delimiter='\t'):
                n=int(row['global_window'])
                if n>s['eligible_complete_windows']:break
                attack=int(row['T_count'])>0
                cls=source if attack else 'normal'
                split=decision(source,n,float(row['valid_first_timestamp']),float(row['valid_last_timestamp']),attack,cfg)
                actual[split][cls]+=1
                if split in ('train','val','test'):buckets[(split,cls)].append(n)
        expected={sp:Counter(v) for sp,v in s['expected_counts'].items()}
        if actual!=expected:raise RuntimeError(f'Frozen counts changed: {source}: {actual} != {expected}')
        counts[source]={sp:dict(c) for sp,c in actual.items()}
        for (split,cls),items in sorted(buckets.items()):
            amount=3 if cls=='normal' else 12
            picks=evenly_spaced(items,amount)
            if source=='normal' and split=='train' and cls=='normal':
                if 2 not in items:raise RuntimeError('Normal window 2 unavailable')
                picks[0]=2  # preregistered legal short-DLC case
            if len(set(picks))!=amount:raise RuntimeError('Sampling collision')
            for n in picks:
                selected.append({'source':source,'split':split,'class':cls,'global_window':n,
                                 'raw_start_line':27*(n-1)+1,'raw_end_line':27*n,
                                 'identity':f'{source}:{n}:raw-{27*(n-1)+1}-{27*n}'})
    by_cell=Counter((x['split'],x['class']) for x in selected)
    if any(v>100 for v in by_cell.values()):raise RuntimeError('Pilot cell exceeds 100')
    result={'config_sha256':sha256(CFG),'selection_rule':cfg['pilot_sampling'],
            'selected':selected,'full_candidate_counts_verified':counts,
            'pilot_cell_counts':{f'{k[0]}/{k[1]}':v for k,v in sorted(by_cell.items())}}
    with PLAN.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'sample_count':len(selected),'pilot_cell_counts':result['pilot_cell_counts']},indent=2))

def build():
    if OUT.exists():raise FileExistsError('Pilot output already exists')
    cfg=json.loads(CFG.read_text(encoding='utf-8'))
    plan=json.loads(PLAN.read_text(encoding='utf-8'))
    if plan['config_sha256']!=sha256(CFG):raise RuntimeError('Config changed after selection')
    captures={}
    input_hashes={}
    for source in SOURCES:
        targets={x['global_window'] for x in plan['selected'] if x['source']==source}
        selected_rows={n:[] for n in targets}
        path=ROOT/cfg['sources'][source]['raw_csv']
        h=hashlib.sha256();rows=0
        with path.open('rb') as f:
            for rows,raw in enumerate(f,1):
                h.update(raw)
                n=(rows-1)//27+1
                if n in targets:selected_rows[n].append(parse_record(raw,source,rows))
        if h.hexdigest()!=cfg['sources'][source]['raw_sha256'] or rows!=cfg['sources'][source]['raw_rows']:
            raise RuntimeError(f'Input hash/count mismatch: {source}')
        input_hashes[source]=h.hexdigest()
        captures[source]=selected_rows
    OUT.mkdir(parents=True)
    manifest=[]
    for item in plan['selected']:
        source=item['source'];n=item['global_window'];records=captures[source][n]
        if len(records)!=27:raise RuntimeError('Incomplete selected window')
        cls=source if any(r['label']=='T' for r in records) else 'normal'
        if cls!=item['class'] or (source=='normal' and n==1):raise RuntimeError('Label/quality mismatch')
        data=image_bytes(records)
        png=OUT/item['split']/item['class']/f'{source}_{n}.png'
        png.parent.mkdir(parents=True,exist_ok=True)
        Image.frombytes('RGB',(9,9),data).save(png,format='PNG')
        with Image.open(png) as im:
            if im.mode!='RGB' or im.size!=(9,9) or im.tobytes()!=data:
                raise RuntimeError(f'Pixel roundtrip mismatch: {png}')
        manifest.append({**item,'raw_csv':cfg['sources'][source]['raw_csv'],
                         'raw_sha256':input_hashes[source],
                         'raw_physical_rows':[r['raw_physical_row'] for r in records],
                         'first_timestamp':records[0]['timestamp'],'last_timestamp':records[-1]['timestamp'],
                         'T_count':sum(r['label']=='T' for r in records),
                         'R_count':sum(r['label']=='R' for r in records),
                         'short_DLC_record_count':sum(r['dlc']<8 for r in records),
                         'DLC_values':[r['dlc'] for r in records],
                         'valid_byte_masks':[r['mask'] for r in records],
                         'png':str(png.relative_to(ROOT)).replace('\\','/'),
                         'png_sha256':sha256(png),'pixel_sha256':hashlib.sha256(data).hexdigest(),
                         'pixel_roundtrip_exact':True})
    manifest_path=OUT/'manifest.jsonl'
    with manifest_path.open('x',encoding='utf-8',newline='\n') as f:
        for row in manifest:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    result={'protocol_version':cfg['protocol_version'],'config_sha256':sha256(CFG),
            'selection_sha256':sha256(PLAN),'manifest_sha256':sha256(manifest_path),
            'input_sha256':input_hashes,'png_count':len(manifest),
            'all_roundtrip_exact':all(x['pixel_roundtrip_exact'] for x in manifest),
            'short_DLC_images':sum(x['short_DLC_record_count']>0 for x in manifest),
            'manifest_relative_path':str(manifest_path.relative_to(ROOT)).replace('\\','/')}
    with (HERE/'pilot_results.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('plan','build'));args=p.parse_args()
    make_plan() if args.action=='plan' else build()
