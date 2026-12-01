"""Read-only timestamp, attack-run and boundary CAN-ID summaries."""
import csv
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'embargo_results.json'
SOURCES=('normal','dos','fuzzy','gear','rpm')
GUARDS=(10,20,50,100)

def cosine(a,b):
    dot=sum(v*b.get(k,0) for k,v in a.items())
    norm=math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
    return dot/norm if norm else None

def main():
    if OUT.exists():raise FileExistsError(OUT)
    cuts=json.loads((ROOT/'09_protocol_feasibility/protocol_counts.json').read_text(encoding='utf-8'))['sources']
    quality=json.loads((HERE/'label_quality_results.json').read_text(encoding='utf-8'))['sources']
    result={}
    for source in SOURCES:
        summary=json.loads((ROOT/'07_window_provenance_validation'/f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
        eligible=cuts[source]['eligible_complete_windows']
        c1,c2=cuts[source]['cut_window_60pct'],cuts[source]['cut_window_80pct']
        wanted=set()
        for c in (c1,c2):wanted.update(range(c-100,c+102))
        windows={}
        runs=[];run=0
        with (ROOT/summary['manifest']).open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f,delimiter='\t'):
                n=int(row['global_window'])
                if n>eligible:break
                attack=int(row['T_count'])>0
                if attack:run+=1
                elif run:runs.append(run);run=0
                if n in wanted:
                    windows[n]={'first':float(row['valid_first_timestamp']),'last':float(row['valid_last_timestamp']),
                                'attack':attack}
        if run:runs.append(run)
        id_counts=defaultdict(Counter)
        last_needed=min(max(wanted),eligible)
        with (ROOT/summary['raw_csv']).open('rb') as f:
            for line,raw in enumerate(f,1):
                n=(line-1)//27+1
                if n>last_needed:break
                if n in wanted:
                    fields=raw.rstrip(b'\r\n').split(b',')
                    canid=fields[2] if source=='normal' else fields[1]
                    id_counts[n][canid.decode('ascii',errors='replace').lower()]+=1
        boundaries=[]
        for cut in (c1,c2):
            guards={}
            for g in GUARDS:
                left_s=windows[cut-g+1]['first'];left_e=windows[cut]['last']
                right_s=windows[cut+1]['first'];right_e=windows[cut+g]['last']
                guards[str(g)]={'left_side_span_s':left_e-left_s,'right_side_span_s':right_e-right_s,
                                'train_to_next_kept_s':windows[cut+g+1]['first']-windows[cut-g]['last'],
                                'left_attack_windows':sum(windows[n]['attack'] for n in range(cut-g+1,cut+1)),
                                'right_attack_windows':sum(windows[n]['attack'] for n in range(cut+1,cut+g+1))}
            left=sum((id_counts[n] for n in range(cut-19,cut+1)),Counter())
            right=sum((id_counts[n] for n in range(cut+1,cut+21)),Counter())
            within_left=[cosine(id_counts[n],id_counts[n+1]) for n in range(cut-19,cut)]
            within_right=[cosine(id_counts[n],id_counts[n+1]) for n in range(cut+1,cut+20)]
            boundaries.append({'cut_window':cut,'guard_seconds':guards,
                               'can_id_20_window_left_top5':left.most_common(5),
                               'can_id_20_window_right_top5':right.most_common(5),
                               'can_id_aggregate_cosine_left_right':cosine(left,right),
                               'can_id_adjacent_cosine_at_boundary':cosine(id_counts[cut],id_counts[cut+1]),
                               'can_id_adjacent_cosine_within_sides_mean':sum(within_left+within_right)/len(within_left+within_right),
                               'attack_at_cut':windows[cut]['attack'],'attack_after_cut':windows[cut+1]['attack']})
        result[source]={'eligible_windows':eligible,'attack_run_count':len(runs),
                        'max_attack_run_windows':max(runs,default=0),
                        'p95_attack_run_windows':sorted(runs)[min(len(runs)-1,math.ceil(.95*len(runs))-1)] if runs else 0,
                        'boundaries':boundaries,
                        'clean_by_guard':quality[source]['clean_by_guard']}
    with OUT.open('x',encoding='utf-8') as f:json.dump({'git_head':'6f17bfe835514ad7393f96e3083eaa4f1c796eda','sources':result},f,indent=2);f.write('\n')
    print(json.dumps({s:{'runs':(v['max_attack_run_windows'],v['p95_attack_run_windows']),
                         'boundary_20_seconds':[b['guard_seconds']['20'] for b in v['boundaries']]} for s,v in result.items()},indent=2))

if __name__=='__main__':main()
