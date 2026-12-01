"""Save small read-only environment/test summary; never enters real build mode."""
import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
out=HERE/'round15_summary.json'
if out.exists():raise FileExistsError(out)
tests=json.loads((HERE/'unit_test_results.json').read_text(encoding='utf-8'))
target=HERE/'outputs'
existing=target
while not existing.exists():existing=existing.parent
ancestors=[ROOT,ROOT/'data',HERE]
reparse=[]
for path in ancestors:
    attributes=getattr(os.stat(path,follow_symlinks=False),'st_file_attributes',0)
    reparse.append({'relative_path':str(path.relative_to(ROOT)) if path!=ROOT else '.',
                    'reparse_point':bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)})
config=ROOT/'11_dataset_builder_pilot/frozen_protocol_v1.json'
summary={'parent_commit':'d329c873cc6526ad76e359fe9edca732bd4af053',
         'config_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),
         'tests':tests,'output_target_relative':str(target.relative_to(ROOT)).replace('\\','/'),
         'output_exists':target.exists(),'nearest_existing_parent':str(existing.relative_to(ROOT)).replace('\\','/'),
         'root_volume':ROOT.resolve().anchor,'output_parent_volume':existing.resolve().anchor,
         'ancestor_reparse_points':reparse,'free_bytes_at_check':shutil.disk_usage(existing).free,
         'full_minimum_free_bytes':6*1024**3,'real_full_executed':False,
         'real_png_generated':0}
out.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'tests':tests['tests_run'],'synthetic_full_images':tests['synthetic_full_images'],
                  'root_volume':summary['root_volume'],'output_volume':summary['output_parent_volume']},indent=2))
