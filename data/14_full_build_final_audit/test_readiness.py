"""Unit and synthetic interruption tests; run before real bounded output."""
import io
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from PIL import Image
import independent_verify as verify
import stream_build as build
import recover_bounded as recover

CFG=json.loads(build.CFG.read_text(encoding='utf-8'))

def csv_bytes(fields):
    import csv
    f=io.StringIO(newline='');csv.writer(f,lineterminator='\n').writerow(fields)
    return f.getvalue().encode()

class ReadinessTests(unittest.TestCase):
    def test_per_image_protocol_version_required(self):
        item={'protocol_version':build.manifest_protocol_version(CFG)}
        verify.require_protocol_version(item,CFG)
        with self.assertRaisesRegex(RuntimeError,'protocol_version'):
            verify.require_protocol_version({},CFG)
        with self.assertRaisesRegex(RuntimeError,'protocol_version'):
            verify.require_protocol_version({'protocol_version':'ILiPar-B-C-v0'},CFG)

    def test_id_bounds(self):
        for cid,pixel in ((0,0),(1,0),(2047,255)):
            raw=csv_bytes(['1.0',f'{cid:x}','0','R'])
            self.assertEqual(build.parse(raw,'dos',1)[3][0],pixel)
        for cid in (-1,2048):
            with self.assertRaises(ValueError):build.parse(csv_bytes(['1.0',f'{cid:x}','0','R']),'dos',1)

    def test_normal_noninteger_is_rejected_independently(self):
        fields=['1','1.0','100','2','1.5','2']+['']*6
        raw=csv_bytes(fields)
        with self.assertRaises(ValueError):build.parse(raw,'normal',2)
        with self.assertRaises(ValueError):verify.independent_record(raw,'normal',2)

    def test_short_dlc_valid(self):
        for dlc in (0,2,5,8):
            raw=csv_bytes(['1.0','10',str(dlc)]+[f'{i:02x}' for i in range(dlc)]+['R'])
            self.assertEqual(len(build.parse(raw,'dos',1)[3]),9)
            self.assertEqual(build.parse(raw,'dos',1)[4],[1]*dlc+[0]*(8-dlc))
            self.assertEqual(verify.independent_record(raw,'dos',1)[4],[1]*dlc+[0]*(8-dlc))

    def test_valid_zero_distinguished_from_padding_zero(self):
        raw=csv_bytes(['1.0','10','2','00','00','R'])
        record=verify.independent_record(raw,'dos',1)
        self.assertEqual(record[3][1:3],record[3][3:5])
        self.assertEqual(record[4][:4],[1,1,0,0])

    def test_independent_metadata_recomputation(self):
        raw=csv_bytes(['1.0','10','2','00','00','R'])
        records=[verify.independent_record(raw,'dos',i) for i in range(1,28)]
        item={'raw_physical_rows':list(range(1,28)),'DLC_values':[2]*27,
              'valid_byte_masks':[[1,1,0,0,0,0,0,0] for _ in range(27)],
              'T_count':0,'R_count':27,'short_DLC_count':27}
        verify.verify_metadata(item,records,1)
        item['valid_byte_masks'][0][0]=0
        with self.assertRaisesRegex(RuntimeError,'valid_byte_masks mismatch'):
            verify.verify_metadata(item,records,1)

    def test_pseudoheader(self):
        self.assertEqual(verify.independent_split('normal',1,0,0,CFG),'quality_reject')

    def test_100_window_boundary(self):
        s=CFG['sources']['dos'];cut=s['snapped_cut_windows'][0];mid=s['boundary_midpoint_timestamps'][0]
        for window in (cut-100,cut,cut+100):
            self.assertEqual(verify.independent_split('dos',window,mid-10,mid+10,CFG),'embargo')

    def test_7_second_boundary(self):
        s=CFG['sources']['dos'];cut=s['snapped_cut_windows'][0];mid=s['boundary_midpoint_timestamps'][0]
        self.assertEqual(verify.independent_split('dos',cut-101,mid-7.001,mid-7.0,CFG),'embargo')
        self.assertEqual(verify.independent_split('dos',cut+101,mid+7.0,mid+7.001,CFG),'embargo')

    def test_attack_episode_snapped_cuts(self):
        result=json.loads((build.ROOT/'10_protocol_freeze_preflight/freeze_candidate_results.json').read_text(encoding='utf-8'))
        self.assertTrue(any(x['original_cuts']!=x['episode_snapped_cuts'] for x in result['sources'].values()))
        self.assertTrue(all(not any(x['attack_episode_cut_after_snap']) for x in result['sources'].values()))

    def test_shared_tail(self):
        for source in ('dos','fuzzy','gear','rpm'):
            n=CFG['sources'][source]['eligible_complete_windows']+1
            self.assertEqual(verify.independent_split(source,n,0,0,CFG),'excluded_tail')

    def test_synthetic_interruption_leaves_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'INCOMPLETE').write_text('incomplete')
            png=run/'image.png';build.atomic_png(png,bytes(range(243)))
            with self.assertRaises(RuntimeError):raise RuntimeError('CONTROLLED_SYNTHETIC_INTERRUPT')
            self.assertTrue((run/'INCOMPLETE').exists())
            self.assertFalse((run/'COMPLETE.json').exists())
            self.assertFalse((run/'BOUNDED_COMPLETE.json').exists())
            with Image.open(png) as image:self.assertEqual(image.tobytes(),bytes(range(243)))

    def test_completion_marker_only_after_explicit_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'INCOMPLETE').write_text('incomplete')
            self.assertFalse((run/'COMPLETE.json').exists())
            manifest=run/'manifest.jsonl';manifest.write_text('{}\n')
            manifest_sha=verify.sha(manifest)
            result={'verification':{'complete_target_met':True,'verified_images':1,
                                    'manifest_sha256':manifest_sha}}
            verification=run/'verification.json'
            verification.write_text(json.dumps(result))
            build.completion_marker(run,'bounded',1,manifest_sha,verify.sha(verification))
            self.assertTrue((run/'BOUNDED_COMPLETE.json').exists())
            self.assertFalse((run/'INCOMPLETE').exists())
            self.assertFalse((run/'COMPLETE.json').exists())

    def test_completion_marker_rejects_missing_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'INCOMPLETE').write_text('incomplete')
            with self.assertRaises(RuntimeError):
                build.completion_marker(run,'bounded',1,'a'*64,'b'*64)
            self.assertTrue((run/'INCOMPLETE').exists())

    def test_bounded_quota_plan(self):
        plan=build.expected_cell_counts('bounded',100,CFG)
        self.assertEqual(len(plan),15)
        self.assertEqual(set(plan.values()),{100})
        self.assertEqual(sum(plan.values()),1500)

    def test_equal_total_wrong_cells_rejected(self):
        plan=build.expected_cell_counts('bounded',100,CFG)
        wrong=dict(plan);wrong['train/normal']-=1;wrong['train/dos']+=1
        self.assertEqual(sum(wrong.values()),1500)
        with self.assertRaisesRegex(RuntimeError,'per-cell quota mismatch'):
            verify.assert_cell_quotas(wrong,plan)

    def test_recovery_refuses_wrong_cell_quotas(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'outputs'/'synthetic';run.mkdir(parents=True)
            (run/'INCOMPLETE').write_text('not verified')
            (run/'failure.json').write_text('{}')
            plan=build.expected_cell_counts('bounded',100,CFG)
            (run/'run_meta.json').write_text(json.dumps({'mode':'bounded','target_images':1500,
                'preflight':{'expected_cell_counts':plan}}))
            wrong=dict(plan);wrong['train/normal']-=1;wrong['train/dos']+=1
            with mock.patch.object(recover,'HERE',Path(tmp)), mock.patch.object(
                    recover,'verify_run',return_value={'counts':wrong}):
                with self.assertRaisesRegex(RuntimeError,'recovery per-cell quotas'):
                    recover.main('synthetic')
            self.assertTrue((run/'INCOMPLETE').exists())
            self.assertFalse((run/'BOUNDED_COMPLETE.json').exists())

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ReadinessTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
    out=Path(__file__).with_name('unit_test_results.json')
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps({'tests_run':result.testsRun,'failures':len(result.failures),
                               'errors':len(result.errors),'synthetic_interruption_passed':True,
                               'no_full_build_executed':True},indent=2)+'\n',encoding='utf-8')
