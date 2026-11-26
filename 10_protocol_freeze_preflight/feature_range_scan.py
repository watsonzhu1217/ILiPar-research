"""Read-only CAN ID range screen for the deterministic scaling decision."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'feature_range_results.json'
SOURCES=('normal','dos','fuzzy','gear','rpm')
def main():
    if OUT.exists():raise FileExistsError(OUT)
    result={}
    for s in SOURCES:
        summary=json.loads((ROOT/'07_window_provenance_validation'/f'{s}_provenance_summary.json').read_text(encoding='utf-8'))
        count=Counter();min_id=None;max_id=None;bad=0
        with (ROOT/summary['raw_csv']).open(encoding='utf-8-sig',newline='') as f:
            for n,line in enumerate(f,1):
                if s=='normal' and n==1:continue
                fields=next(csv.reader((line,)))
                try:
                    val=int(fields[2]) if s=='normal' else int(fields[1],16)
                except (ValueError,IndexError):bad+=1;continue
                min_id=val if min_id is None else min(min_id,val)
                max_id=val if max_id is None else max(max_id,val)
                if val<0:count['negative']+=1
                count['fits_11bit' if val<=0x7ff else 'exceeds_11bit']+=1
                if val>0x1fffffff:count['exceeds_29bit']+=1
        result[s]={'raw_csv':summary['raw_csv'],'min_can_id':min_id,'max_can_id':max_id,'max_can_id_hex':hex(max_id),
                   'count':dict(count),'parse_errors':bad,'frame_type_ide_flag_available':False}
    with OUT.open('x',encoding='utf-8') as f:json.dump({'git_head':'6f17bfe835514ad7393f96e3083eaa4f1c796eda','sources':result},f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
