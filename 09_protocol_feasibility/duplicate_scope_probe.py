"""Bounded pre-gap duplicate screen using 128-row block hashes and exact candidates.

Samples two small byte-position regions per attack CSV. This cannot prove absence
outside the sampled regions and never performs all-file pairwise comparison.
"""
import hashlib
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'duplicate_scope_results.json'
SOURCES = ('dos', 'fuzzy', 'gear', 'rpm')
REGION_ROWS = 4096
BLOCK_ROWS = 128
FRACTIONS = (0.0, 0.2)

def sample(path, fraction, pre_gap_end_byte):
    size = path.stat().st_size
    offset = int(size * fraction)
    if offset >= pre_gap_end_byte:
        raise ValueError('Sample begins in shared tail')
    with path.open('rb') as f:
        f.seek(offset)
        if offset:
            f.readline()  # discard partial physical line
        begin = f.tell()
        lines = [f.readline() for _ in range(REGION_ROWS)]
        end = f.tell()
    if not all(lines) or end >= pre_gap_end_byte:
        raise ValueError('Sample reaches EOF or shared tail')
    return begin, end, lines

def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    identity = json.loads((ROOT / '08_shared_tail_investigation/tail_identity_results.json').read_text(encoding='utf-8'))
    tail_bytes = {s:v['tail_bytes'] for s,v in identity['phases'][0]['sources'].items()}
    samples = {}
    regions = []
    for source in SOURCES:
        summary = json.loads((ROOT / '07_window_provenance_validation' /
                              f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
        path = ROOT / summary['raw_csv']
        pre_end = path.stat().st_size - tail_bytes[source]
        for fraction in FRACTIONS:
            begin,end,lines = sample(path, fraction, pre_end)
            key = f'{source}@{fraction}'
            samples[key] = {}
            for i in range(REGION_ROWS - BLOCK_ROWS + 1):
                raw = b''.join(lines[i:i+BLOCK_ROWS])
                h = hashlib.sha256(raw).hexdigest()
                samples[key].setdefault(h, (i,raw))
            regions.append({'region':key, 'raw_csv':summary['raw_csv'], 'raw_full_sha256':summary['sha256']['raw_csv'],
                            'first_byte_offset':begin, 'end_byte_offset_exclusive':end,
                            'pre_gap_end_byte_offset_exclusive':pre_end,
                            'sampled_rows':REGION_ROWS, 'unique_128_row_hashes':len(samples[key])})
    pairs = []
    for left,right in combinations(SOURCES,2):
        matches = []
        for fraction_l in FRACTIONS:
            for fraction_r in FRACTIONS:
                a,b = samples[f'{left}@{fraction_l}'],samples[f'{right}@{fraction_r}']
                for h in a.keys() & b.keys():
                    il,bl = a[h]
                    ir,br = b[h]
                    if bl != br:
                        raise RuntimeError('SHA-256 candidate not exactly equal')
                    matches.append({'left_region_fraction':fraction_l,'right_region_fraction':fraction_r,
                                    'left_row_offset':il,'right_row_offset':ir,'sha256':h})
        pairs.append({'left':left,'right':right,'matched_exact_128_row_blocks':len(matches),
                      'first_matches':matches[:5]})
    result = {'git_head':'a59c92293898a063b5b6e81beb5164ca2c24ec87',
              'command':r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\09_protocol_feasibility\duplicate_scope_probe.py'",
              'scope':'Two 4096-row regions per source at file byte fractions 0 and 0.2, confirmed before shared-tail byte boundary; rolling 128-row exact byte blocks, all offsets within regions. No whole-prefix negative proof.',
              'regions':regions,'pairs':pairs}
    with OUT.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    print(json.dumps({'pairs':pairs},indent=2))

if __name__ == '__main__':
    main()
