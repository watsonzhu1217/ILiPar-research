"""Compute episode-snapped, 7-second plus 100-window embargo candidate counts."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'freeze_candidate_results.json'
SOURCES=('normal','dos','fuzzy','gear','rpm')
SECONDS=7.0
WINDOWS=100

def main():
    if OUT.exists():raise FileExistsError(OUT)
    baseline=json.loads((ROOT/'09_protocol_feasibility/protocol_counts.json').read_text(encoding='utf-8'))['sources']
    duplicate=json.loads((HERE/'full_duplicate_results.json').read_text(encoding='utf-8'))
    if any(x['fingerprint_candidate_groups'] for x in duplicate['matches'].values()):
        raise RuntimeError('Full exact-byte duplicate screen has candidates')
    totals={sp:Counter() for sp in ('train','val','test','embargo','quality_reject')}
    sources={}
    for source in SOURCES:
        summary=json.loads((ROOT/'07_window_provenance_validation'/f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
        rows=[]
        with (ROOT/summary['manifest']).open(encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                if len(rows)>=baseline[source]['eligible_complete_windows']:break
                rows.append((float(r['valid_first_timestamp']),float(r['valid_last_timestamp']),bool(int(r['T_count']))))
        n=len(rows)
        if n!=baseline[source]['eligible_complete_windows']:raise RuntimeError(source)
        original=[baseline[source]['cut_window_60pct'],baseline[source]['cut_window_80pct']]
        cuts=[]
        for cut in original:
            if source!='normal' and rows[cut-1][2] and rows[cut][2]:
                left=cut
                while left>0 and rows[left-1][2]:left-=1
                right=cut
                while right<n and rows[right][2]:right+=1
                cut=(left if cut-left<=right-cut else right)
            cuts.append(cut)
        if not (0<cuts[0]<cuts[1]<n):raise RuntimeError('Invalid snapped cuts')
        times=[(rows[c-1][1]+rows[c][0])/2 for c in cuts]
        source_counts={sp:Counter() for sp in totals}
        first_kept={};last_kept={}
        for i,(first,last,attack) in enumerate(rows,1):
            cls=source if attack else 'normal'
            if source=='normal' and i==1:
                split='quality_reject'
            elif any((abs(i-c)<=WINDOWS or (i<=c and last>=t-SECONDS) or (i>c and first<=t+SECONDS)) for c,t in zip(cuts,times)):
                split='embargo'
            elif i<=cuts[0]:split='train'
            elif i<=cuts[1]:split='val'
            else:split='test'
            source_counts[split][cls]+=1;totals[split][cls]+=1
            if split in ('train','val','test'):
                first_kept.setdefault(split,i)
                last_kept[split]=i
        kept_gaps=[rows[first_kept['val']-1][0]-rows[last_kept['train']-1][1],
                   rows[first_kept['test']-1][0]-rows[last_kept['val']-1][1]]
        if min(kept_gaps)<2*SECONDS:
            raise RuntimeError(f'Time embargo failed: {source}/{kept_gaps}')
        sources[source]={'original_cuts':original,'episode_snapped_cuts':cuts,
                         'boundary_midpoint_timestamps':times,
                         'actual_kept_gap_seconds':kept_gaps,
                         'attack_episode_cut_after_snap':[rows[c-1][2] and rows[c][2] for c in cuts],
                         'counts':{sp:dict(c) for sp,c in source_counts.items()},
                         'eligible_windows':n,
                         'count_conserved':sum(sum(c.values()) for c in source_counts.values())==n}
    result={'git_head':'6f17bfe835514ad7393f96e3083eaa4f1c796eda',
            'rule':'Start with per-source 60/80 percentile complete-window cuts. If cut is within a maximal contiguous T-window run, snap to nearest run edge; ties choose earlier edge. Exclude at least 100 windows each side plus every window within 7 seconds on either side of boundary midpoint. Keep old 27-row anchor; exclude normal window 1 pseudoheader. Shared tail excluded.',
            'seconds_each_side':SECONDS,'windows_each_side':WINDOWS,
            'sources':sources,'total_counts':{sp:dict(c) for sp,c in totals.items()}}
    with OUT.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result['total_counts'],indent=2))

if __name__=='__main__':main()
