"""Read-only valid-DLC data byte range and integer audit."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'byte_range_results.json'
def main():
    if OUT.exists():raise FileExistsError(OUT)
    out={}
    for s in ('normal','dos','fuzzy','gear','rpm'):
        summary=json.loads((ROOT/'07_window_provenance_validation'/f'{s}_provenance_summary.json').read_text(encoding='utf-8'))
        counts={'valid_bytes':0,'noninteger':0,'out_of_range':0,'parse_error':0,'min':255,'max':0}
        with (ROOT/summary['raw_csv']).open(encoding='utf-8-sig',newline='') as f:
            for row,line in enumerate(f,1):
                if s=='normal' and row==1:continue
                fields=next(csv.reader((line,)))
                dlc=int(fields[3] if s=='normal' else fields[2]); start=4 if s=='normal' else 3
                for value in fields[start:start+dlc]:
                    try:
                        numeric=float(value) if s=='normal' else int(value,16)
                        if numeric!=int(numeric):counts['noninteger']+=1
                        if not 0<=numeric<=255:counts['out_of_range']+=1
                        counts['min']=min(counts['min'],numeric);counts['max']=max(counts['max'],numeric)
                        counts['valid_bytes']+=1
                    except ValueError:counts['parse_error']+=1
        out[s]=counts
    with OUT.open('x',encoding='utf-8') as f:json.dump({'git_head':'6f17bfe835514ad7393f96e3083eaa4f1c796eda','sources':out},f,indent=2);f.write('\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
