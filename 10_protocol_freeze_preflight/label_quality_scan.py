"""Read-only raw CSV label/DLC audit with original 27-row anchor preserved."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'label_quality_results.json'
SOURCES=('normal','dos','fuzzy','gear','rpm')
GUARDS=(10,20,50,100)

def main():
    if OUT.exists(): raise FileExistsError(OUT)
    cuts=json.loads((ROOT/'09_protocol_feasibility/protocol_counts.json').read_text(encoding='utf-8'))['sources']
    result={}
    for source in SOURCES:
        summary=json.loads((ROOT/'07_window_provenance_validation'/f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
        raw=ROOT/summary['raw_csv']
        total=summary['counts']['raw_rows']
        label_counts=Counter(); dlc_counts=Counter(); bad=Counter(); windows=Counter(); clean={g:{sp:Counter() for sp in ('train','val','test','embargo')} for g in GUARDS}
        eligible=cuts[source]['eligible_complete_windows']
        c1,c2=cuts[source]['cut_window_60pct'],cuts[source]['cut_window_80pct']
        window_bad=False; window_T=False
        with raw.open(encoding='utf-8-sig',newline='') as f:
            for line,rawtext in enumerate(f,1):
                fields=next(csv.reader((rawtext,)))
                pseudo=(source=='normal' and line==1)
                outside_dlc_nonzero=False
                if pseudo:
                    bad['pseudoheader_record']+=1
                if source=='normal':
                    label_counts['source_assigned_R']+=1
                    # normal.csv has no label; first row is a header-like pseudo-message
                    label='R'
                    try: dlc=int(fields[3])
                    except (ValueError,IndexError): dlc=None
                    # normal raw schema: row-index,timestamp,CAN_ID,DLC, eight
                    # fixed-width payload slots; DLC says how many are valid.
                    payload_len=max(0,len(fields)-4)
                else:
                    label=fields[-1].strip() if len(fields)>=4 else ''
                    label_counts[label if label in ('R','T') else ('missing' if not label else 'other')]+=1
                    try: dlc=int(fields[2])
                    except (ValueError,IndexError): dlc=None
                    payload_len=max(0,len(fields)-4) if label in ('R','T') else max(0,len(fields)-3)
                if dlc is None or not 0<=dlc<=8:
                    bad['invalid_DLC']+=1
                else:
                    dlc_counts[str(dlc)]+=1
                    if source=='normal':
                        if payload_len!=8: bad['missing_fixed_payload_slots']+=1
                        if dlc<8:
                            bad['fixed_width_extra_slots_records']+=1
                            try:
                                outside_dlc_nonzero=any(x.strip() and float(x)!=0 for x in fields[4+dlc:12])
                                if outside_dlc_nonzero:
                                    bad['nonzero_payload_outside_DLC']+=1
                            except ValueError:
                                outside_dlc_nonzero=True
                                bad['nonzero_payload_outside_DLC']+=1
                    elif payload_len!=dlc:bad['DLC_payload_mismatch']+=1
                if source!='normal' and label not in ('R','T'):bad['nonexplicit_label']+=1
                row_bad=pseudo or dlc is None or not 0<=dlc<=8 or (source=='normal' and (payload_len!=8 or outside_dlc_nonzero)) or (source!='normal' and (payload_len!=dlc or label not in ('R','T')))
                window_bad|=row_bad;window_T|=(label=='T')
                if line%27==0:
                    win=line//27
                    if win<=eligible:
                        for guard in GUARDS:
                            if c1-guard<win<=c1+guard or c2-guard<win<=c2+guard: split='embargo'
                            elif win<=c1:split='train'
                            elif win<=c2:split='val'
                            else:split='test'
                            cls=source if window_T else 'normal'
                            clean[guard][split][cls+'_rejected' if window_bad else cls+'_kept']+=1
                    if window_bad: windows['all_file_bad_windows']+=1
                    windows['all_file_complete_windows']+=1
                    window_bad=False;window_T=False
        if line!=total:raise RuntimeError(f'Row count changed: {source}/{line}/{total}')
        result[source]={'raw_csv':summary['raw_csv'],'raw_rows':total,'labels':dict(label_counts),
                        'dlc':dict(dlc_counts),'anomalies':dict(bad),'window_counts':dict(windows),
                        'clean_by_guard':{str(g):{sp:dict(c) for sp,c in splits.items()} for g,splits in clean.items()},
                        'remainder_rows':total%27}
    with OUT.open('x',encoding='utf-8') as f:json.dump({'git_head':'6f17bfe835514ad7393f96e3083eaa4f1c796eda','sources':result},f,indent=2);f.write('\n')
    print(json.dumps({s:{'labels':x['labels'],'anomalies':x['anomalies']} for s,x in result.items()},indent=2))

if __name__=='__main__':main()
