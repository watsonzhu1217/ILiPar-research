"""Safe v1.0 streaming builder with per-record DLC/mask provenance.

Full mode exists for later authorization and is not invoked in this round.
"""
import argparse
import ctypes
import csv
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from PIL import Image
from independent_verify import sha,verify_run

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CFG=ROOT/'11_dataset_builder_pilot'/'frozen_protocol_v1.json'
CFG_SHA='c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6'
SOURCES=('normal','dos','fuzzy','gear','rpm')

def peak_working_set_bytes():
    if os.name!='nt':return None
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),
                  ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                  ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                  ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                  ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t),
                  ('PrivateUsage',ctypes.c_size_t)]
    counters=Counters();counters.cb=ctypes.sizeof(counters)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    psapi=ctypes.WinDLL('psapi',use_last_error=True)
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype=ctypes.c_int
    ok=psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb)
    if not ok:raise OSError('GetProcessMemoryInfo failed')
    return counters.PeakWorkingSetSize

def atomic_png(path,pixels):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    temp=path.with_suffix('.png.tmp')
    if temp.exists():raise FileExistsError(temp)
    Image.frombytes('RGB',(9,9),pixels).save(temp,format='PNG')
    os.replace(temp,path)

def completion_marker(run_dir,mode,images,manifest_sha,verification_sha):
    run_dir=Path(run_dir)
    marker='COMPLETE.json' if mode=='full' else 'BOUNDED_COMPLETE.json'
    if (run_dir/marker).exists():raise FileExistsError('already complete')
    verification=run_dir/'verification.json'
    if not verification.is_file() or sha(verification)!=verification_sha:
        raise RuntimeError('verified result missing or changed')
    checked=json.loads(verification.read_text(encoding='utf-8'))
    proof=checked.get('verification',checked.get('verified',{}))
    if not proof.get('complete_target_met') or proof.get('verified_images')!=images or proof.get('manifest_sha256')!=manifest_sha:
        raise RuntimeError('completion proof missing or inconsistent')
    if sha(run_dir/'manifest.jsonl')!=manifest_sha:
        raise RuntimeError('manifest changed after verification')
    tmp=run_dir/(marker+'.tmp')
    tmp.write_text(json.dumps({'manifest_sha256':manifest_sha,'images':images,
                               'mode':mode,'verification_sha256':verification_sha},indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,run_dir/marker)
    (run_dir/'INCOMPLETE').unlink()

def parse(raw,source,row):
    f=next(csv.reader((raw.decode('utf-8-sig').rstrip('\r\n'),)))
    if source=='normal':
        if row==1 or len(f)!=12:raise ValueError('normal pseudoheader/field count')
        timestamp=f[1];cid=int(f[2]);dlc=int(f[3]);payload=f[4:4+dlc];label='R'
        if any(x.strip() and float(x)!=0 for x in f[4+dlc:12]):raise ValueError('nonzero outside DLC')
        vals=[]
        for x in payload:
            v=float(x)
            if not v.is_integer():raise ValueError('noninteger normal byte')
            vals.append(int(v))
    else:
        if len(f)<4:raise ValueError('short attack record')
        timestamp=f[0];cid=int(f[1],16);dlc=int(f[2]);label=f[-1].strip()
        if label not in ('R','T') or len(f)!=dlc+4:raise ValueError('attack label/DLC mismatch')
        vals=[int(x,16) for x in f[3:-1]]
    if not 0<=cid<=2047 or not 0<=dlc<=8 or len(vals)!=dlc or any(not 0<=x<=255 for x in vals):
        raise ValueError('CAN ID/DLC/byte range')
    mask=[1]*dlc+[0]*(8-dlc)
    return timestamp,label,dlc,bytes([255*cid//2047]+vals+[0]*(8-dlc)),mask

def manifest_protocol_version(cfg):
    return cfg['protocol_version']

def builder_split(source,n,first,last,cfg):
    s=cfg['sources'][source]
    if n>s['eligible_complete_windows']:return 'tail_excluded'
    if source=='normal' and n==1:return 'quality_reject'
    for cut,t in zip(s['snapped_cut_windows'],s['boundary_midpoint_timestamps']):
        if abs(n-cut)<=100 or (n<=cut and last>=t-7) or (n>cut and first<=t+7):return 'embargo'
    a,b=s['snapped_cut_windows']
    return 'train' if n<=a else 'val' if n<=b else 'test'

def preflight(mode):
    if sha(CFG)!=CFG_SHA:raise RuntimeError('frozen config SHA differs')
    cfg=json.loads(CFG.read_text(encoding='utf-8'))
    if cfg['protocol_version']!='ILiPar-B-C-v1.0':raise RuntimeError('protocol changed')
    input_hashes={};tsv_hashes={};counts={}
    for source in SOURCES:
        spec=cfg['sources'][source]
        raw=ROOT/spec['raw_csv']
        if sha(raw)!=spec['raw_sha256']:raise RuntimeError(f'raw SHA mismatch: {source}')
        summary=json.loads((ROOT/'07_window_provenance_validation'/f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
        tsv=ROOT/summary['manifest']
        if sha(tsv)!=summary['sha256']['manifest']:raise RuntimeError(f'TSV SHA mismatch: {source}')
        input_hashes[source]=spec['raw_sha256'];tsv_hashes[source]=summary['sha256']['manifest']
        actual={k:Counter() for k in ('train','val','test','embargo','quality_reject')}
        with tsv.open(encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                n=int(r['global_window'])
                if n>spec['eligible_complete_windows']:break
                split=builder_split(source,n,float(r['valid_first_timestamp']),float(r['valid_last_timestamp']),cfg)
                cls=source if int(r['T_count']) else 'normal'
                actual[split][cls]+=1
        if {k:dict(v) for k,v in actual.items()}!=spec['expected_counts']:
            raise RuntimeError(f'counts differ from frozen config: {source}')
        counts[source]={k:dict(v) for k,v in actual.items()}
    full_target=sum(sum(cfg['expected_total_counts'][sp].values()) for sp in ('train','val','test'))
    if full_target!=509835:raise RuntimeError('full target changed')
    target=full_target if mode=='full' else 1500
    needed=6*1024**3 if mode=='full' else 200_000_000
    output_parent=HERE/'outputs'
    probe=output_parent
    while not probe.exists():probe=probe.parent
    root_volume=ROOT.resolve().anchor
    output_volume=probe.resolve().anchor
    if output_volume!=root_volume:
        free=shutil.disk_usage(probe).free
    else:
        free=shutil.disk_usage(ROOT).free
    if free<needed:raise RuntimeError(f'insufficient output space: {free}<{needed}')
    return cfg,{'raw_sha256':input_hashes,'tsv_sha256':tsv_hashes,'full_target':full_target,
                'target_images':target,'free_bytes_before':free,'frozen_counts':counts,
                'output_relative_path':str(output_parent.relative_to(ROOT)).replace('\\','/'),
                'output_existing_parent':str(probe.resolve()),'output_volume':output_volume,
                'root_volume':root_volume,'minimum_free_bytes':needed,'space_requirement_met':True}

def expected_cell_counts(mode,per_cell,cfg):
    if mode=='full':
        return {f'{split}/{cls}':count for split,classes in cfg['expected_total_counts'].items()
                if split in ('train','val','test') for cls,count in classes.items()}
    return {f'{split}/{cls}':per_cell for split in ('train','val','test')
            for cls in ('normal','dos','fuzzy','gear','rpm')}

def run(mode,run_id,inject_after=None,per_cell=100,max_images=None):
    if not run_id.replace('-','').replace('_','').isalnum():raise ValueError('unsafe run id')
    if mode=='bounded' and (per_cell<5 or per_cell>100 or per_cell%5):
        raise ValueError('bounded per-cell count must be divisible by five and within 5..100')
    if max_images is not None:
        raise ValueError('partial bounded quotas cannot be marked complete; use per-cell quota')
    cfg,check=preflight(mode)  # all SHA/count/space checks before any output
    if mode=='bounded':check['target_images']=15*per_cell
    check['expected_cell_counts']=expected_cell_counts(mode,per_cell,cfg)
    run_dir=HERE/'outputs'/run_id
    if run_dir.exists():raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir/'INCOMPLETE').write_text('Unverified output. Never use for training.\n',encoding='utf-8')
    meta={'protocol_version':cfg['protocol_version'],'config_sha256':CFG_SHA,'mode':mode,
          'target_images':check['target_images'],'per_cell':per_cell,'preflight':check,
          'status':'INCOMPLETE until a verified completion marker exists',
          'recovery':'retain this run as unverified; start a new run_id; never merge partial outputs'}
    (run_dir/'run_meta.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    selected=0;png_bytes=0;manifest_bytes=0;encode_seconds=0.0
    t0=time.perf_counter()
    manifest=run_dir/'manifest.jsonl'
    try:
      with manifest.open('x',encoding='utf-8',newline='\n') as out:
        for source in SOURCES:
            spec=cfg['sources'][source]
            summary=json.loads((ROOT/'07_window_provenance_validation'/f'{source}_provenance_summary.json').read_text(encoding='utf-8'))
            tsv=ROOT/summary['manifest'];raw=ROOT/spec['raw_csv']
            seen=Counter()
            target_ranks={}
            if mode=='bounded':
                for split in ('train','val','test'):
                    for cls in ('normal',source):
                        if source=='normal' and cls=='normal':amount=per_cell//5
                        elif source!='normal' and cls=='normal':amount=per_cell//5
                        elif source!='normal':amount=per_cell
                        else:continue
                        count=spec['expected_counts'][split].get(cls,0)
                        target_ranks[(split,cls)]=({(count+1)//2} if amount==1 else
                            {i*(count-1)//(amount-1)+1 for i in range(amount)})
            with tsv.open(encoding='utf-8',newline='') as tf,raw.open('rb') as rf:
                next(tf)
                previous=0
                for r in csv.DictReader(tf,fieldnames=['source_id','global_window','raw_start_line','raw_end_line','processed_start_line','processed_end_line','raw_first_timestamp','raw_last_timestamp','valid_first_timestamp','valid_last_timestamp','T_count','R_count','expected_class','image_group','within_group_index','candidate_split','candidate_png','pseudoheader_count','timestamp_invalid_count','timestamp_backward_count','timestamp_duplicate_count','timestamp_gap_gt_1s_count','raw_processed_label_mismatch_count','raw_processed_feature_mismatch_count'],delimiter='\t'):
                    n=int(r['global_window'])
                    if n>spec['eligible_complete_windows']:break
                    if n!=previous+1:raise RuntimeError('TSV window sequence gap')
                    previous=n
                    split=builder_split(source,n,float(r['valid_first_timestamp']),float(r['valid_last_timestamp']),cfg)
                    cls=source if int(r['T_count']) else 'normal'
                    use=split in ('train','val','test')
                    if use:
                        seen[(split,cls)]+=1
                        if mode=='bounded':use=seen[(split,cls)] in target_ranks[(split,cls)]
                    window=[rf.readline() for _ in range(27)]
                    if any(not x for x in window):raise RuntimeError('raw early EOF')
                    if not use:continue
                    start=time.perf_counter()
                    records=[parse(line,source,(n-1)*27+i+1) for i,line in enumerate(window)]
                    label=source if any(x[1]=='T' for x in records) else 'normal'
                    if label!=cls or sum(x[1]=='T' for x in records)!=int(r['T_count']):
                        raise RuntimeError('raw/TSV label differs')
                    pixels=b''.join(x[3] for x in records)
                    if len(pixels)!=243:raise RuntimeError('wrong pixel count')
                    rel=f'images/{split}/{cls}/{source}_{n}.png'
                    png=run_dir/rel
                    atomic_png(png,pixels)
                    png_hash=sha(png);png_bytes+=png.stat().st_size
                    item={'protocol_version':manifest_protocol_version(cfg),
                          'identity':f'{source}:{n}:raw-{(n-1)*27+1}-{n*27}',
                          'source':source,'split':split,'class':cls,'global_window':n,
                          'raw_csv':spec['raw_csv'],'raw_sha256':spec['raw_sha256'],
                          'raw_start_line':(n-1)*27+1,'raw_end_line':n*27,
                          'raw_physical_rows':list(range((n-1)*27+1,n*27+1)),
                          'first_timestamp':records[0][0],'last_timestamp':records[-1][0],
                          'T_count':sum(x[1]=='T' for x in records),
                          'R_count':sum(x[1]=='R' for x in records),
                          'DLC_values':[x[2] for x in records],
                          'valid_byte_masks':[x[4] for x in records],
                          'short_DLC_count':sum(x[2]<8 for x in records),
                          'png_rel':rel,'png_sha256':png_hash,
                          'pixel_sha256':hashlib.sha256(pixels).hexdigest()}
                    row=json.dumps(item,ensure_ascii=False)+'\n'
                    out.write(row);manifest_bytes+=len(row.encode('utf-8'))
                    selected+=1;encode_seconds+=time.perf_counter()-start
                    if selected%100==0:out.flush();os.fsync(out.fileno())
                    if inject_after and selected>=inject_after:raise RuntimeError('CONTROLLED_FAULT_INJECTION')
        out.flush();os.fsync(out.fileno())
      if selected!=check['target_images']:raise RuntimeError(f'image count {selected} != target {check["target_images"]}')
      t_verify=time.perf_counter()
      verified=verify_run(run_dir,require_complete=(mode=='full'))
      verify_seconds=time.perf_counter()-t_verify
      if not verified['complete_target_met']:raise RuntimeError('independent target not met')
      if verified['counts']!=check['expected_cell_counts']:
          raise RuntimeError('independent per-cell quota mismatch')
      if sum(1 for _ in run_dir.rglob('*.png'))!=selected:raise RuntimeError('PNG file count mismatch')
      result={'status':'verified','mode':mode,'images':selected,'png_bytes':png_bytes,
              'manifest_bytes':manifest_bytes,'encode_and_png_hash_seconds':encode_seconds,
              'mean_image_encode_and_hash_seconds':encode_seconds/selected,
              'independent_verify_seconds':verify_seconds,'elapsed_seconds':time.perf_counter()-t0,
              'peak_working_set_bytes':peak_working_set_bytes(),
              'verification':verified}
      (run_dir/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
      completion_marker(run_dir,mode,selected,verified['manifest_sha256'],sha(run_dir/'verification.json'))
      return result
    except BaseException as exc:
      failure={'status':'INCOMPLETE','error':repr(exc),'images_manifested_at_exception':selected,
               'manifest_bytes_written':manifest_bytes,
               'recovery':'do not train on this directory; verify each partial image or rerun under a new run_id'}
      (run_dir/'failure.json').write_text(json.dumps(failure,indent=2)+'\n',encoding='utf-8')
      raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('bounded','full'),default='bounded')
    p.add_argument('--run-id',required=True)
    p.add_argument('--inject-failure-after',type=int)
    p.add_argument('--per-cell',type=int,default=100)
    p.add_argument('--max-images',type=int,help='deprecated; partial quotas cannot be verified as complete')
    p.add_argument('--allow-full',action='store_true')
    a=p.parse_args()
    if a.mode=='full' and not a.allow_full:raise SystemExit('Full build requires later explicit authorization and --allow-full')
    print(json.dumps(run(a.mode,a.run_id,a.inject_failure_after,a.per_cell,a.max_images),indent=2))
