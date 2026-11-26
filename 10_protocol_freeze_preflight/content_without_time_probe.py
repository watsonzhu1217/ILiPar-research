"""Bounded, timestamp-excluded content screen; no physical-identity claim."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'content_without_time_results.json'
SOURCES=('normal','dos','fuzzy','gear','rpm')
ROWS=4096
FRACTIONS=(0.0,0.2)

def sample(path,fraction,pre_end):
    with path.open('rb') as f:
        f.seek(int(path.stat().st_size*fraction))
        if fraction:f.readline()
        start=f.tell()
        lines=[f.readline() for _ in range(ROWS)]
        end=f.tell()
    if not all(lines) or end>=pre_end:raise ValueError('Sample beyond pre-gap region')
    return start,end,lines

def content(line,source):
    fields=next(csv.reader((line.decode('utf-8-sig').rstrip('\r\n'),)))
    if source=='normal':
        if fields[0]=='':return None  # pseudoheader
        can_id=int(fields[2]);dlc=int(fields[3])
        payload=tuple(int(float(x)) for x in fields[4:4+dlc])
        # Normal R is source-assigned; retain that distinction in provenance,
        # but use the semantic value R for content comparison only.
        return (can_id,dlc,payload,'R')
    can_id=int(fields[1],16);dlc=int(fields[2])
    payload=tuple(int(x,16) for x in fields[3:3+dlc])
    return (can_id,dlc,payload,fields[-1].strip())

def main():
    if OUT.exists():raise FileExistsError(OUT)
    ident=json.loads((ROOT/'08_shared_tail_investigation/tail_identity_results.json').read_text(encoding='utf-8'))
    tail={s:x['tail_bytes'] for s,x in ident['phases'][0]['sources'].items()}
    regions=[];record_map={};seq_map={}
    for source in SOURCES:
        summary=json.loads((ROOT/'07_window_provenance_validation'/f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
        path=ROOT/summary['raw_csv']
        pre_end=path.stat().st_size-(tail[source] if source!='normal' else 0)
        for fraction in FRACTIONS:
            start,end,lines=sample(path,fraction,pre_end)
            key=f'{source}@{fraction}'
            values=[content(x,source) for x in lines]
            regions.append({'key':key,'rows':ROWS,'byte_start':start,'byte_end':end})
            for i,value in enumerate(values):
                if value is not None:record_map.setdefault(value,[]).append((key,i))
            for i in range(ROWS-26):
                block=tuple(values[i:i+27])
                if None not in block:seq_map.setdefault(block,[]).append((key,i))
    def summary(mapping):
        pairs=Counter(); examples=[]
        for value,positions in mapping.items():
            if len(positions)<2:continue
            sources={x[0].split('@')[0] for x in positions}
            if len(sources)>1:
                for s in sources:pairs[s]+=1
                if len(examples)<5:examples.append({'positions':positions[:8],
                                                      'content_sha256':hashlib.sha256(repr(value).encode()).hexdigest()})
        return {'cross_source_distinct_content_groups_by_source':dict(pairs),'first_examples':examples,
                'candidate_comparison_is_exact_tuple_equality':True}
    result={'git_head':'6f17bfe835514ad7393f96e3083eaa4f1c796eda',
            'scope':'Eight 4096-row regions; timestamp and normal row index removed; CAN ID, DLC and effective payload bytes converted to integer semantic tuples with R/T value. Normal R is source-assigned, not explicit. Exact tuple verification in sampled regions. No physical identity inference.',
            'regions':regions,'record':summary(record_map),'sequence_27':summary(seq_map)}
    with OUT.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'record':result['record']['cross_source_distinct_content_groups_by_source'],
                      'sequence_27':result['sequence_27']['cross_source_distinct_content_groups_by_source']},indent=2))

if __name__=='__main__':main()
