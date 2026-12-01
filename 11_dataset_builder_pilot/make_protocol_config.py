"""Materialize the approved v1.0 design into a versioned, read-only-input config."""
import json
import platform
import sys
from pathlib import Path
import PIL

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'frozen_protocol_v1.json'
BASE='189357623335e5dd786f7f1e0efbef7c25e8121d'
def main():
    if OUT.exists():raise FileExistsError(OUT)
    old=json.loads((ROOT/'09_protocol_feasibility/protocol_counts.json').read_text(encoding='utf-8'))
    new=json.loads((ROOT/'10_protocol_freeze_preflight/freeze_candidate_results.json').read_text(encoding='utf-8'))
    phase=json.loads((ROOT/'08_shared_tail_investigation/phase_class_results.json').read_text(encoding='utf-8'))
    tail_starts={x['source']:x['gap_start_raw_physical_line_inclusive'] for x in phase['sources']}
    sources={}
    for source in ('normal','dos','fuzzy','gear','rpm'):
        a,b=old['sources'][source],new['sources'][source]
        sources[source]={'raw_csv':a['raw_csv'],'raw_sha256':a['raw_sha256'],
                         'raw_rows':a['raw_rows'],'eligible_complete_windows':a['eligible_complete_windows'],
                         'initial_cut_windows':b['original_cuts'],'snapped_cut_windows':b['episode_snapped_cuts'],
                         'boundary_midpoint_timestamps':b['boundary_midpoint_timestamps'],
                         'expected_counts':b['counts']}
    cfg={'protocol_version':'ILiPar-B-C-v1.0','git_baseline_commit':BASE,
         'inputs_from':'09_protocol_feasibility/protocol_counts.json and 10_protocol_freeze_preflight/freeze_candidate_results.json',
         'window_anchor':'raw physical row 1; consecutive nonoverlapping 27 rows; no re-anchoring after rejection',
         'window_rows':27,'shape':[9,9,3],
         'shared_tail':{'canonical_raw_stream_group':'shared-tail-08',
                        'relative_row_base':1,'rows_per_source':891068,
                        'raw_start_physical_line_inclusive':tail_starts,
                        'identity_rule':'one canonical group and same relative raw row across four files; B excludes every source copy'},
         'split':{'initial_fraction_cuts':[0.6,0.8],
                  'snap_rule':'if both adjacent windows contain T, move to nearest edge of maximal contiguous T run; tie earlier',
                  'minimum_windows_each_side':100,'minimum_seconds_each_side':7.0,
                  'shared_tail_B':'exclude_entire_group','normal_pseudoheader_window':'reject_window_1'},
         'label':{'attack_source_explicit_values':['R','T'],'window_attack_if_any_T':True,
                  'normal_source_label':'source_assigned_R','invalid_record':'reject_whole_original_window'},
         'encoding':{'feature_order':['CAN_ID']+[f'Data[{i}]' for i in range(8)],
                     'can_id_min':0,'can_id_max':2047,'data_byte_min':0,'data_byte_max':255,
                     'can_id_normalization':'id/2047','valid_byte_normalization':'byte/255',
                     'invalid_DLC_slots':'zero_pixel_and_manifest_mask',
                     'pixel_quantization':'floor(255*x), uint8; no clipping of invalid input',
                     'array_order':'27x9 row-major reshape 9x9x3 RGB',
                     'exclude_from_pixels':['Label','timestamp','source','DLC','mask']},
         'quantile_transformer':'not fitted; future preregistered train-only sensitivity comparison',
         'pilot_sampling':{'attack_windows_per_split_class':12,'normal_windows_per_split_source':3,
                           'deterministic_rule':'equally spaced by global window rank; normal/train includes source-normal window 2 for legal short-DLC case',
                           'max_per_split_class':100,'seed':42},
         'sources':sources,'expected_total_counts':new['total_counts'],
         'acceptance':{'strict_input_sha256':True,'all_count_conservation':True,'no_embargo_or_tail_PNG':True,
                       'pixel_roundtrip_exact':True,'no_training_or_full_build':True},
         'environment':{'python':sys.version.split()[0],'pillow':PIL.__version__,'os':platform.platform()}}
    with OUT.open('x',encoding='utf-8',newline='\n') as f:json.dump(cfg,f,ensure_ascii=False,indent=2);f.write('\n')
    print(OUT)
if __name__=='__main__':main()
