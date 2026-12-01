"""Real full control-flow tests on a temporary five-source miniature dataset."""
import copy
import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import stream_build as build
import independent_verify as verify

SOURCES=build.SOURCES

def hash_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class FullIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack=ExitStack();cls.tmp=Path(cls.stack.enter_context(tempfile.TemporaryDirectory()))
        cls.root=cls.tmp;cls.here=cls.root/'data/15_full_build_integrity_gate';cls.here.mkdir(parents=True)
        (cls.root/'11_dataset_builder_pilot').mkdir()
        (cls.root/'07_window_provenance_validation/outputs').mkdir(parents=True)
        cfg={'protocol_version':'ILiPar-B-C-v1.0','sources':{},'expected_total_counts':
             {s:{} for s in ('train','val','test')}}
        tsvhash={};rawhash={};target=0
        for source in SOURCES:
            raw=cls.root/f'{source}.csv';tsv=cls.root/f'07_window_provenance_validation/outputs/{source}_windows.tsv'
            spec={'raw_csv':raw.name,'eligible_complete_windows':430,'snapped_cut_windows':[110,320],
                  'boundary_midpoint_timestamps':[110.5,320.5]}
            source_counts={s:Counter() for s in ('train','val','test','embargo','quality_reject')}
            with raw.open('w',encoding='utf-8',newline='') as rf,tsv.open('w',encoding='utf-8',newline='') as tf:
                rw=csv.writer(rf,lineterminator='\n');tw=csv.writer(tf,delimiter='\t',lineterminator='\n')
                tw.writerow(['header']*24)
                for n in range(1,431):
                    first=n+0.001;last=n+0.027
                    tcount=27 if source!='normal' and n%2==0 else 0
                    for i in range(1,28):
                        ts=f'{n+i/1000:.3f}'
                        if source=='normal' and n==1 and i==1:
                            rw.writerow(['','0','1','8']+['0']*8)  # isolated pseudoheader pollution
                        elif source=='normal':rw.writerow(['x',ts,'100','8']+['0']*8)
                        else:rw.writerow([ts,'100','8']+['00']*8+['T' if tcount else 'R'])
                    split=verify.independent_split(source,n,first,last,{'sources':{source:spec}})
                    clsname=source if tcount else 'normal'
                    source_counts[split][clsname]+=1
                    if split in cfg['expected_total_counts']:
                        cfg['expected_total_counts'][split][clsname]=cfg['expected_total_counts'][split].get(clsname,0)+1
                        target+=1
                    row=['']*24;row[1]=n;row[8]=f'{first:.3f}';row[9]=f'{last:.3f}';row[10]=tcount
                    tw.writerow(row)
            spec['raw_sha256']=hash_file(raw)
            spec['expected_counts']={k:dict(v) for k,v in source_counts.items()}
            cfg['sources'][source]=spec;rawhash[source]=spec['raw_sha256'];tsvhash[source]=hash_file(tsv)
            summary={'manifest':str(tsv.relative_to(cls.root)).replace('\\','/'),
                     'sha256':{'manifest':tsvhash[source]}}
            (cls.root/'07_window_provenance_validation'/f'{source}_provenance_summary.json').write_text(json.dumps(summary))
        cls.cfg=cfg;cls.target=target
        cls.cfgpath=cls.root/'11_dataset_builder_pilot/frozen_protocol_v1.json'
        cls.cfgpath.write_text(json.dumps(cfg))
        for obj,name,value in [(build,'ROOT',cls.root),(build,'HERE',cls.here),(build,'CFG',cls.cfgpath),
                               (build,'CFG_SHA',hash_file(cls.cfgpath)),(verify,'ROOT',cls.root),
                               (verify,'CFG',cls.cfgpath)]:
            cls.stack.enter_context(mock.patch.object(obj,name,value))
        check={'raw_sha256':rawhash,'tsv_sha256':tsvhash,'full_target':target,
               'target_images':target,'free_bytes_before':10**10,'frozen_counts':{}}
        cls.stack.enter_context(mock.patch.object(build,'preflight',return_value=(cfg,check)))
        cls.success=cls.here/'outputs/success'
        cls.result=build.run('full','success')

    @classmethod
    def tearDownClass(cls):cls.stack.close()

    def test_full_success(self):
        run=self.success
        self.assertEqual(self.result['verification']['full_coverage']['expected_windows'],self.target)
        self.assertEqual(self.result['verification']['full_coverage']['exact_matches'],self.target)
        self.assertEqual(len(self.result['verification']['counts']),15)
        self.assertTrue((run/'COMPLETE.json').exists())
        self.assertFalse((run/'INCOMPLETE').exists())
        self.assertFalse((run/'BOUNDED_COMPLETE.json').exists())
        self.assertEqual(sum(1 for _ in run.rglob('*.png')),self.target)

    def mutate(self,change):
        lines=(self.success/'manifest.jsonl').read_text(encoding='utf-8').splitlines()
        change(lines)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'manifest.jsonl';path.write_text('\n'.join(lines)+'\n')
            with self.assertRaises(RuntimeError):verify.verify_full_coverage(path,self.cfg)

    def test_missing_record(self):self.mutate(lambda x:x.pop(1))
    def test_repeated_record(self):self.mutate(lambda x:x.insert(2,x[1]))
    def test_swapped_order(self):self.mutate(lambda x:x.__setitem__(slice(1,3),x[1:3][::-1]))
    def test_replaced_identity_same_cell(self):
        def change(lines):
            item=json.loads(lines[1]);item['global_window']+=2
            item['identity']=f"{item['source']}:{item['global_window']}:raw-{(item['global_window']-1)*27+1}-{item['global_window']*27}"
            item['raw_start_line']=(item['global_window']-1)*27+1;item['raw_end_line']=item['global_window']*27
            lines[1]=json.dumps(item)
        self.mutate(change)
    def test_extra_record(self):self.mutate(lambda x:x.append(x[-1]))
    def test_early_end(self):self.mutate(lambda x:x.__delitem__(slice(len(x)//2,None)))
    def test_extra_after_end(self):self.mutate(lambda x:x.append(x[0]))
    def test_blank_jsonl(self):self.mutate(lambda x:x.insert(1,''))
    def test_invalid_jsonl(self):self.mutate(lambda x:x.insert(1,'{bad'))

    def test_source_count_wrong_global_unchanged(self):
        cfg=copy.deepcopy(self.cfg)
        cfg['sources']['dos']['expected_counts']['train']['normal']+=1
        cfg['sources']['fuzzy']['expected_counts']['train']['normal']-=1
        with self.assertRaisesRegex(RuntimeError,'source expected_counts'):
            verify.verify_full_coverage(self.success/'manifest.jsonl',cfg)

    def test_global_count_wrong(self):
        cfg=copy.deepcopy(self.cfg);cfg['expected_total_counts']['train']['normal']+=1
        with self.assertRaisesRegex(RuntimeError,'global expected_total_counts'):
            verify.verify_full_coverage(self.success/'manifest.jsonl',cfg)

    def test_run_meta_versions_and_hash(self):
        path=self.success/'run_meta.json';original=path.read_bytes();meta=json.loads(original)
        try:
            for key,value in [('protocol_version',None),('protocol_version','wrong'),
                              ('config_sha256','0'*64)]:
                edited=copy.deepcopy(meta)
                if value is None:edited.pop(key)
                else:edited[key]=value
                path.write_text(json.dumps(edited))
                with self.assertRaises(RuntimeError):verify.verify_run(self.success,require_complete=True)
        finally:path.write_bytes(original)
        self.assertTrue(verify.verify_run(self.success,require_complete=True)['complete_target_met'])

    def test_full_injected_interruption(self):
        with self.assertRaisesRegex(RuntimeError,'CONTROLLED_FAULT_INJECTION'):
            build.run('full','fault',inject_after=1)
        run=self.here/'outputs/fault'
        self.assertTrue((run/'INCOMPLETE').exists() and (run/'failure.json').exists())
        self.assertEqual(sum(1 for _ in run.rglob('*.png')),1)
        self.assertEqual(len((run/'manifest.jsonl').read_text().splitlines()),1)
        self.assertFalse((run/'COMPLETE.json').exists() or (run/'BOUNDED_COMPLETE.json').exists())
        with self.assertRaisesRegex(RuntimeError,'not a failed bounded run'):
            import recover_bounded as recover
            with mock.patch.object(recover,'HERE',self.here):recover.main('fault')

    def test_independent_verifier_failure_blocks_complete(self):
        with mock.patch.object(build,'verify_run',return_value={'complete_target_met':False}):
            with self.assertRaisesRegex(RuntimeError,'independent target not met'):
                build.run('full','verify_fail')
        run=self.here/'outputs/verify_fail'
        self.assertTrue((run/'INCOMPLETE').exists())
        self.assertFalse((run/'COMPLETE.json').exists())
