"""Final read-only metadata verification. Does not read evaluation data contents."""
from pathlib import Path
import json,hashlib
D=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\topic1_final')
before=json.loads((D/'inventory/source_tree_before.json').read_text(encoding='utf-8-sig'))
old={r['path']:r for r in before['files']}
new={}
for root in before['roots']:
 for p in Path(root).rglob('*'):
  if p.is_file():
   s=p.stat();new[str(p)]={'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
changed=[{'before':old[p],'after':new[p]} for p in old.keys()&new.keys() if old[p]!=new[p]]
added=sorted(new.keys()-old.keys());missing=sorted(old.keys()-new.keys())
result={'status':'PASS' if not(changed or added or missing) else 'DIFFERENCES_FOUND',
 'roots':before['roots'],'before_files':len(old),'after_files':len(new),
 'changed':changed,'added':added,'missing':missing,
 'scope':'size+mtime_ns for every original inventoried file; scientific source/checkpoint SHA separately verified by each stage',
 'internal_test_contents_read':False}
out=D/'inventory/ORIGINAL_FILES_UNCHANGED.json'
if out.exists():raise RuntimeError('No overwrite')
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ('changed','added','missing')},ensure_ascii=False))
if result['status']!='PASS':raise RuntimeError('Original file differences must be reported; do not silently repair')

