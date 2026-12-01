"""Read-only, provisional window counts for three protocol candidates.

Requires Round-07 ignored TSVs; never writes historical data or images.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'protocol_counts.json'
SOURCES = ('normal', 'dos', 'fuzzy', 'gear', 'rpm')
CLASSES = {'normal': 'Normal', 'dos': 'DoS', 'fuzzy': 'Fuzzy', 'gear': 'Gear', 'rpm': 'RPM'}
EMBARGO_WINDOWS = 20  # provisional 540-message buffer per boundary, not a proven decorrelation time

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    phase = json.loads((ROOT / '08_shared_tail_investigation/phase_class_results.json').read_text(encoding='utf-8'))
    gaps = {x['source']: x['gap_start_raw_physical_line_inclusive'] for x in phase['sources']}
    historical = {k: Counter() for k in ('train', 'val', 'test')}
    candidate = {k: Counter() for k in ('train', 'val', 'test', 'embargo')}
    stress = {'normal_independent_test': 0, 'source_normal_pregap_test': {},
              'shared_tail_canonical_raw_rows': 891068,
              'shared_tail_canonical_nonoverlap_27_windows': 891068 // 27}
    source_rows = {}
    for source in SOURCES:
        summary = json.loads((ROOT / '07_window_provenance_validation' /
                              f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
        manifest = ROOT / summary['manifest']
        if digest(manifest) != summary['sha256']['manifest']:
            raise RuntimeError(f'Manifest SHA mismatch: {source}')
        total = summary['counts']['complete_windows']
        if source == 'normal':
            eligible = total
        else:
            gap = gaps[source]
            eligible = (gap - 1) // 27  # complete windows strictly before gap
        cut1, cut2 = eligible * 60 // 100, eligible * 80 // 100
        counts = Counter()
        with manifest.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f, delimiter='\t'):
                number = int(row['global_window'])
                attack = int(row['T_count']) > 0
                label = CLASSES[source] if attack else 'Normal'
                historical[row['candidate_split']][label] += 1 if row['image_group'] == ('main_normal' if source == 'normal' else 'attack') else 0
                if source != 'normal' and number > eligible:
                    continue
                if source != 'normal' and int(row['raw_end_line']) >= gaps[source]:
                    raise RuntimeError(f'Boundary window included: {source}/{number}')
                if cut1 - EMBARGO_WINDOWS < number <= cut1 + EMBARGO_WINDOWS or cut2 - EMBARGO_WINDOWS < number <= cut2 + EMBARGO_WINDOWS:
                    split = 'embargo'
                elif number <= cut1:
                    split = 'train'
                elif number <= cut2:
                    split = 'val'
                else:
                    split = 'test'
                candidate[split][label] += 1
                counts[(split, 'attack' if attack else 'normal')] += 1
        if source == 'normal':
            stress['normal_independent_test'] = counts[('test', 'normal')]
        else:
            stress['source_normal_pregap_test'][source] = counts[('test', 'normal')]
        source_rows[source] = {'raw_csv': summary['raw_csv'], 'raw_sha256': summary['sha256']['raw_csv'],
                               'raw_rows': summary['counts']['raw_rows'], 'eligible_complete_windows': eligible,
                               'cut_window_60pct': cut1, 'cut_window_80pct': cut2,
                               'candidate_counts': {f'{k[0]}_{k[1]}': v for k, v in counts.items()},
                               'excluded_shared_tail_and_cross_boundary_windows': total - eligible}
    result = {
        'git_head': 'a59c92293898a063b5b6e81beb5164ca2c24ec87',
        'command': r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\09_protocol_feasibility\protocol_counts.py'",
        'method': 'Within each source, chronological 60/20/20 complete-window ranks before the >1s gap; independent normal uses all complete windows. Remove 20 windows on each side of both rank boundaries. No tail in B.',
        'embargo_windows_each_side': EMBARGO_WINDOWS,
        'embargo_raw_messages_each_side': EMBARGO_WINDOWS * 27,
        'historical_main_five_class': {k: dict(v) for k,v in historical.items()},
        'candidate_B': {k: dict(v) for k,v in candidate.items()},
        'candidate_C': stress, 'sources': source_rows,
        'window_overlap_between_B_splits_within_source': 0,
        'cross_source_pregap_raw_overlap': 'not established; bounded duplicate probe cannot prove zero',
    }
    with OUT.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'candidate_B': result['candidate_B'], 'historical': result['historical_main_five_class']}, indent=2))

if __name__ == '__main__':
    main()
