"""Complete exact-byte 1/27/128-row prefix screen with disk partitions.

Reads four attack prefixes and the independent normal CSV. Fingerprint hits are
verified by seeking original files. Excludes the already proven common suffix.
"""
import collections
import hashlib
import json
import os
import shutil
import struct
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'full_duplicate_results.json'
TMP = HERE / 'outputs' / 'fingerprint_partitions'
SOURCES = ('normal','dos','fuzzy','gear','rpm')
PACK = struct.Struct('<QBQI')  # 8-byte fingerprint, source id, starting byte, starting row
MASK = (1 << 64) - 1
BASE = 1000003
SIZES = (1,27,128)

def main():
    if OUT.exists() or TMP.exists():
        raise FileExistsError('Refusing to overwrite existing duplicate scan output')
    phase = json.loads((ROOT/'08_shared_tail_investigation/phase_class_results.json').read_text(encoding='utf-8'))
    gaps = {x['source']:x['gap_start_raw_physical_line_inclusive'] for x in phase['sources']}
    summaries = [json.loads((ROOT/'07_window_provenance_validation'/f'{s}_provenance_summary.json').read_text(encoding='utf-8')) for s in SOURCES]
    limits = [x['counts']['raw_rows'] if s=='normal' else gaps[s]-1 for s,x in zip(SOURCES,summaries)]
    predicted = sum(max(0,n-k+1) for n in limits for k in SIZES) * PACK.size
    free = shutil.disk_usage(ROOT).free
    if predicted > 1_500_000_000 or free < predicted + 500_000_000:
        raise RuntimeError(f'Resource budget violated: predicted={predicted}, free={free}')
    TMP.mkdir(parents=True)
    files = {(k,b): (TMP/f'{k}_{b:02x}.bin').open('wb') for k in SIZES for b in range(256)}
    source_stats=[]
    t0=time.monotonic()
    powers={k:pow(BASE,k-1,1<<64) for k in SIZES}
    try:
        for sid,(source,summary,limit) in enumerate(zip(SOURCES,summaries,limits)):
            path=ROOT/summary['raw_csv']
            queues={k:collections.deque() for k in SIZES}
            rolls={k:0 for k in SIZES}
            full_hash=hashlib.sha256()
            with path.open('rb') as f:
                for row in range(1,limit+1):
                    offset=f.tell()
                    line=f.readline()
                    if not line: raise RuntimeError(f'Early EOF: {source}/{row}')
                    full_hash.update(line)
                    value=int.from_bytes(hashlib.blake2b(line,digest_size=8).digest(),'little')
                    for k in SIZES:
                        q=queues[k]
                        if len(q)==k:
                            old=q.popleft()
                            rolls[k]=(rolls[k]-old[0]*powers[k]) & MASK
                        q.append((value,offset,row))
                        rolls[k]=(rolls[k]*BASE+value) & MASK
                        if len(q)==k:
                            fingerprint=rolls[k]
                            files[(k,fingerprint&255)].write(PACK.pack(fingerprint,sid,q[0][1],q[0][2]))
            source_stats.append({'source':source,'path':summary['raw_csv'],'rows_scanned':limit,
                                 'prefix_sha256':full_hash.hexdigest(),'elapsed_s':round(time.monotonic()-t0,2)})
    finally:
        for f in files.values(): f.close()
    matches={str(k):{'fingerprint_candidate_groups':0,'exact_equal_groups':0,
                     'cross_source_groups':0,'cross_split_groups':0,'examples':[]} for k in SIZES}
    checked=0
    def exact(entry_a,entry_b,k):
        _,sid_a,off_a,_=entry_a
        _,sid_b,off_b,_=entry_b
        with (ROOT/summaries[sid_a]['raw_csv']).open('rb') as fa,(ROOT/summaries[sid_b]['raw_csv']).open('rb') as fb:
            fa.seek(off_a);fb.seek(off_b)
            return all(fa.readline()==fb.readline() for _ in range(k))
    cuts=json.loads((ROOT/'09_protocol_feasibility/protocol_counts.json').read_text(encoding='utf-8'))['sources']
    def split(entry):
        _,sid,_,row=entry
        source=SOURCES[sid]
        win=(row-1)//27+1
        c1,c2=cuts[source]['cut_window_60pct'],cuts[source]['cut_window_80pct']
        guard=20
        if c1-guard < win <= c1+guard or c2-guard < win <= c2+guard: return 'embargo'
        return 'train' if win<=c1 else 'val' if win<=c2 else 'test'
    for k in SIZES:
        target=matches[str(k)]
        for b in range(256):
            path=TMP/f'{k}_{b:02x}.bin'
            data=path.read_bytes()
            if len(data)%PACK.size: raise RuntimeError('Corrupt partition')
            entries=[PACK.unpack_from(data,i) for i in range(0,len(data),PACK.size)]
            entries.sort(key=lambda x:x[0])
            i=0
            while i<len(entries):
                j=i+1
                while j<len(entries) and entries[j][0]==entries[i][0]:j+=1
                if j-i>1:
                    target['fingerprint_candidate_groups']+=1
                    reps=[]
                    exact_groups=[]
                    for entry in entries[i:j]:
                        assigned=False
                        for g,rep in enumerate(reps):
                            checked+=1
                            if exact(entry,rep,k):
                                exact_groups[g].append(entry);assigned=True;break
                        if not assigned:
                            reps.append(entry);exact_groups.append([entry])
                    for group in exact_groups:
                        if len(group)<2:continue
                        target['exact_equal_groups']+=1
                        source_ids={e[1] for e in group}
                        split_ids={split(e) for e in group}
                        if len(source_ids)>1: target['cross_source_groups']+=1
                        if len(split_ids-{'embargo'})>1: target['cross_split_groups']+=1
                        if len(target['examples'])<12:
                            target['examples'].append([{'source':SOURCES[e[1]],'start_row':e[3],
                                                        'split_of_first_row':split(e)} for e in group[:8]])
                i=j
            path.unlink()  # only our own partition; bounds checked above
    TMP.rmdir()
    result={'git_head':'6f17bfe835514ad7393f96e3083eaa4f1c796eda',
            'scope':'Exact raw bytes, attack prefixes before gap plus full independent normal, all sliding positions, sizes 1/27/128. Matches re-read and byte-verified.',
            'estimated_index_bytes':predicted,'max_partition_entries':None,
            'source_stats':source_stats,'exact_comparisons':checked,'matches':matches,
            'elapsed_s':round(time.monotonic()-t0,2)}
    with OUT.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'matches':matches,'elapsed_s':result['elapsed_s']},indent=2))

if __name__=='__main__': main()
