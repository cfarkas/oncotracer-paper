#!/usr/bin/env python3
"""Check deterministic overlay-validation receipt serialization only."""
import ast,hashlib,importlib.util,json,tempfile
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
BASE=Path(__file__).resolve().parents[1];SOURCE=BASE/'scripts/10_validate_publication_overlay.py'

def stamp(path):
 path=Path(path).resolve();return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def main():
 tree=ast.parse(SOURCE.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='write_validation_stable')
 ns=dict(Path=Path,json=json,builder=SimpleNamespace(utc_now=lambda:'test completion time'))
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCE),'exec'),ns);write=ns['write_validation_stable'];checks=[]
 def check(name,value):
  if not value:raise AssertionError(name)
  checks.append(name)
 with tempfile.TemporaryDirectory(prefix='overlay_receipt_') as tmp:
  target=Path(tmp)/'validation.json';first=dict(status='passed',completed_at='original time',checks=2,results=['b','a'],manifest=dict(sha256='abc',mtime_ns=1))
  check('Initial proof written',write(target,first));before=(target.read_bytes(),target.stat().st_mtime_ns)
  check('Check list sorted without loss',json.loads(target.read_text())['results']==['a','b'])
  check('Pure repeat leaves proof unchanged',not write(target,first))
  second=dict(first,completed_at='later time',results=['a','b']);check('Completion metadata and check order do not rewrite proof',not write(target,second))
  check('Prior proof bytes, completed_at and file mtime preserved',before==(target.read_bytes(),target.stat().st_mtime_ns) and json.loads(target.read_text())['completed_at']=='original time')
  changed=dict(second,manifest=dict(sha256='def',mtime_ns=1));check('Scientific identity change writes new proof',write(target,changed))
  check('Changed proof receives current completion timestamp',json.loads(target.read_text())['completed_at']=='later time')
  changed=dict(changed,manifest=dict(sha256='def',mtime_ns=2));check('Input identity mtimes remain substantive guards',write(target,changed))
  source_replay=dict(status='passed',checks=['third','first','second']);check('Source replay proof written',write(target,source_replay))
  check('Source replay check list sorted',json.loads(target.read_text())['checks']==['first','second','third'])
  before=(target.read_bytes(),target.stat().st_mtime_ns);check('Source replay repeat stable',not write(target,dict(source_replay,checks=['second','third','first'])))
  check('Source replay bytes/mtime retained',before==(target.read_bytes(),target.stat().st_mtime_ns))
 # A mixed NA/numeric column must preserve original numeric text exactly.
 frame_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='frame')
 frame_ns=dict(pd=pd);exec(compile(ast.Module(body=[frame_node],type_ignores=[]),str(SOURCE),'exec'),frame_ns)
 with tempfile.TemporaryDirectory(prefix='overlay_column_types_') as tmp:
  old=Path(tmp)/'old.tsv';new=Path(tmp)/'new.tsv'
  header='sample\tlower95\n';row='retained\t0.007744386664126068\n'
  old.write_text(header+row);new.write_text(header+row+'recalled\tNA\n')
  a=frame_ns['frame'](old,strings=True);b=frame_ns['frame'](new,strings=True).iloc[:1]
  pd.testing.assert_frame_equal(a,b,check_exact=True)
  check('Mixed missing/numeric column preserves identical original decimal text',True)
  new.write_text(header+row.replace('126068','126069')+'recalled\tNA\n')
  b=frame_ns['frame'](new,strings=True).iloc[:1]
  try:pd.testing.assert_frame_equal(a,b,check_exact=True)
  except AssertionError:changed_rejected=True
  else:changed_rejected=False
  check('One-digit original-value mutation is rejected without a numerical tolerance',changed_rejected)
 result=dict(status='passed',checks=checks,validator=stamp(SOURCE),test_script=stamp(__file__),scope='Temporary receipt and serialized-column fixtures only; no overlay, inference or source-data changes')
 target=BASE/'publication_overlay_checks/receipt_serialization_validation.json';target.write_text(json.dumps(result,indent=2)+'\n');print('PASS',len(checks),'overlay proof serialization checks;',target)
if __name__=='__main__':main()
