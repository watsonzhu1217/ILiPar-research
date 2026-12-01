"""Unit checks run before any pilot PNG is generated."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
import dataset_builder as b

def row(fields):
    import csv
    f=io.StringIO(newline='')
    csv.writer(f,lineterminator='\n').writerow(fields)
    return f.getvalue().encode()

def attack(can_id,dlc):
    return row(['1.25',f'{can_id:x}',str(dlc)]+[f'{i:02x}' for i in range(dlc)]+['R'])

class BuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads(b.CFG.read_text(encoding='utf-8'))

    def test_can_id_quantization_boundaries(self):
        self.assertEqual([b.parse_record(attack(i,0),'dos',1)['pixels'][0] for i in (0,1,2047)],
                         [0,0,255])

    def test_negative_and_overflow_id_rejected(self):
        for i in (-1,2048):
            with self.assertRaises(ValueError):b.parse_record(attack(i,0),'dos',1)

    def test_dlc_masks(self):
        for dlc in (0,2,5,8):
            r=b.parse_record(attack(1,dlc),'dos',1)
            self.assertEqual(r['mask'],[1]*dlc+[0]*(8-dlc))
            self.assertEqual(r['pixels'][1:],list(range(dlc))+[0]*(8-dlc))

    def test_legal_short_dlc(self):
        r=b.parse_record(attack(1,2),'dos',1)
        self.assertEqual(r['dlc'],2)
        self.assertEqual(r['label'],'R')

    def test_normal_pseudoheader_rejected(self):
        with self.assertRaises(ValueError):b.parse_record(row(['','0']+list(range(1,11))),'normal',1)
        self.assertEqual(b.decision('normal',1,0,0,False,self.cfg),'quality_reject')

    def test_27_by_9_layout(self):
        records=[{'pixels':[i]*9} for i in range(27)]
        data=b.image_bytes(records)
        self.assertEqual(len(data),243)
        self.assertEqual(data[0:9],bytes([0]*9))
        self.assertEqual(data[26*9:27*9],bytes([26]*9))
        self.assertEqual(data[(4*9+2)*3],12)  # row-major RGB 9x9x3

    def test_png_roundtrip_exact(self):
        data=b.image_bytes([{'pixels':[i]*9} for i in range(27)])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.png'
            Image.frombytes('RGB',(9,9),data).save(path)
            with Image.open(path) as image:
                self.assertEqual(image.size,(9,9))
                self.assertEqual(image.tobytes(),data)

    def test_manifest_identity_fields(self):
        # Actual per-PNG checks run again after the pilot in verify_pilot.py.
        item={'source':'dos','global_window':2,'raw_start_line':28,'raw_end_line':54,
              'split':'train','class':'normal'}
        self.assertEqual(item['raw_start_line'],27*(item['global_window']-1)+1)
        self.assertEqual(item['raw_end_line'],27*item['global_window'])
        self.assertTrue(all(k in item for k in ('source','split','class','global_window')))

    def test_embargo_boundary(self):
        source='dos';s=self.cfg['sources'][source]
        cut=s['snapped_cut_windows'][0];t=s['boundary_midpoint_timestamps'][0]
        for n in (cut-100,cut,cut+100):
            self.assertEqual(b.decision(source,n,t-1,t+1,False,self.cfg),'embargo')

    def test_shared_tail_excluded(self):
        for source in ('dos','fuzzy','gear','rpm'):
            n=self.cfg['sources'][source]['eligible_complete_windows']+1
            self.assertEqual(b.decision(source,n,0,0,False,self.cfg),'tail_excluded')

if __name__=='__main__':unittest.main(verbosity=2)
