"""Independently re-read 189 raw windows and verify PNG, labels, split and provenance."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from PIL import Image
import dataset_builder as builder

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'outputs'/'v1_pilot'

def independently_encode(raw,source,row):
    f=next(csv.reader((raw.decode('utf-8-sig').rstrip('\r\n'),)))
    if source=='normal':
        if row==1 or len(f)!=12:raise ValueError('normal pseudoheader or malformed')
        timestamp=f[1];cid=int(f[2]);dlc=int(f[3]);payload=f[4:4+dlc];label='R'
        if any(x.strip() and float(x)!=0 for x in f[4+dlc:12]):raise ValueError('nonzero invalid normal byte')
        data=[int(float(x)) for x in payload]
    else:
        timestamp=f[0];cid=int(f[1],16);dlc=int(f[2]);label=f[-1].strip()
        if len(f)!=dlc+4 or label not in ('R','T'):raise ValueError('attack malformed')
        data=[int(x,16) for x in f[3:-1]]
    if not 0<=cid<=2047 or not 0<=dlc<=8 or len(data)!=dlc or any(not 0<=x<=255 for x in data):
        raise ValueError('range or DLC')
    return {'pixels':bytes([255*cid//2047]+data+[0]*(8-dlc)),
            'mask':[1]*dlc+[0]*(8-dlc),'label':label,'timestamp':timestamp,'row':row,'dlc':dlc}

def main():
    pixel_out=HERE/'pixel_roundtrip_results.json'
    integrity_out=HERE/'split_label_integrity_results.json'
    if pixel_out.exists() or integrity_out.exists():raise FileExistsError('Refusing to overwrite verification results')
    cfg=json.loads(builder.CFG.read_text(encoding='utf-8'))
    selection=json.loads(builder.PLAN.read_text(encoding='utf-8'))
    pilot=json.loads((HERE/'pilot_results.json').read_text(encoding='utf-8'))
    manifest_path=OUT/'manifest.jsonl'
    if builder.sha256(manifest_path)!=pilot['manifest_sha256'] or builder.sha256(builder.PLAN)!=pilot['selection_sha256']:
        raise RuntimeError('Frozen output hash mismatch')
    manifest=[json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines()]
    if len(manifest)!=len(selection['selected']) or len(manifest)!=189:raise RuntimeError('Manifest count mismatch')
    captured={}
    for source in ('normal','dos','fuzzy','gear','rpm'):
        wanted={x['global_window'] for x in manifest if x['source']==source}
        rows={n:[] for n in wanted}
        path=ROOT/cfg['sources'][source]['raw_csv']
        h=hashlib.sha256()
        with path.open('rb') as f:
            for physical,raw in enumerate(f,1):
                h.update(raw)
                n=(physical-1)//27+1
                if n in wanted:rows[n].append(independently_encode(raw,source,physical))
        if h.hexdigest()!=cfg['sources'][source]['raw_sha256']:raise RuntimeError('Raw input SHA mismatch')
        captured[source]=rows
    cells=Counter();short_count=0;pixel_count=0;first_example=None
    for chosen,item in zip(selection['selected'],manifest):
        for key in ('source','split','class','global_window','raw_start_line','raw_end_line','identity'):
            if chosen[key]!=item[key]:raise RuntimeError(f'Selection/manifest mismatch: {key}')
        source=item['source'];n=item['global_window'];records=captured[source][n]
        if len(records)!=27 or n>cfg['sources'][source]['eligible_complete_windows']:
            raise RuntimeError('Tail or incomplete window')
        first=float(records[0]['timestamp']);last=float(records[-1]['timestamp'])
        split=builder.decision(source,n,first,last,any(x['label']=='T' for x in records),cfg)
        cls=source if any(x['label']=='T' for x in records) else 'normal'
        if split!=item['split'] or cls!=item['class'] or item['T_count']!=sum(x['label']=='T' for x in records):
            raise RuntimeError('Split/label mismatch')
        if item['raw_physical_rows']!=[x['row'] for x in records] or item['valid_byte_masks']!=[x['mask'] for x in records]:
            raise RuntimeError('Raw identity or mask mismatch')
        expected=b''.join(x['pixels'] for x in records)
        png=ROOT/item['png']
        if builder.sha256(png)!=item['png_sha256'] or hashlib.sha256(expected).hexdigest()!=item['pixel_sha256']:
            raise RuntimeError('PNG or pixel SHA mismatch')
        with Image.open(png) as im:
            if im.mode!='RGB' or im.size!=(9,9) or im.tobytes()!=expected:
                raise RuntimeError('Independent pixel roundtrip mismatch')
        cells[(item['split'],item['class'])]+=1
        short_count+=any(x['dlc']<8 for x in records)
        pixel_count+=len(expected)
        if first_example is None:first_example={'png':item['png'],'source':source,'window':n,
                                                 'raw_rows':[records[0]['row'],records[-1]['row']],
                                                 'split':split,'class':cls,'png_sha256':item['png_sha256']}
    if any(v>100 for v in cells.values()) or len(cells)!=15:raise RuntimeError('Pilot cell coverage violated')
    pix={'images_verified':len(manifest),'pixel_bytes_verified':pixel_count,'all_exact':True,
         'short_DLC_images':short_count,'first_example':first_example}
    integrity={'images_verified':len(manifest),'selection_sha256':pilot['selection_sha256'],
               'manifest_sha256':pilot['manifest_sha256'],'no_tail_or_embargo':True,
               'all_source_class_split_labels_match':True,'all_raw_rows_and_masks_match':True,
               'cell_counts':{f'{k[0]}/{k[1]}':v for k,v in sorted(cells.items())}}
    with pixel_out.open('x',encoding='utf-8',newline='\n') as f:json.dump(pix,f,indent=2);f.write('\n')
    with integrity_out.open('x',encoding='utf-8',newline='\n') as f:json.dump(integrity,f,indent=2);f.write('\n')
    print(json.dumps({'pixels':pix,'integrity':integrity},indent=2))
if __name__=='__main__':main()
