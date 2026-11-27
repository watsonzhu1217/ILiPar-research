"""Run all round-15 tests and save the actual unittest result once."""
import json
import sys
import unittest
from pathlib import Path
from test_full_integration import FullIntegration

HERE=Path(__file__).resolve().parent
out=HERE/'unit_test_results.json'
if out.exists():raise FileExistsError(out)
suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_*.py')
result=unittest.TextTestRunner(verbosity=1).run(suite)
coverage=FullIntegration.result['verification']['full_coverage'] if hasattr(FullIntegration,'result') else None
data={'tests_run':result.testsRun,'passed':result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
      'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),
      'synthetic_full_images':getattr(FullIntegration,'target',None),
      'synthetic_full_coverage':coverage,'real_full_build_executed':False,
      'real_png_created':0,'temporary_fixture_auto_removed':True}
out.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
if not result.wasSuccessful():sys.exit(1)
