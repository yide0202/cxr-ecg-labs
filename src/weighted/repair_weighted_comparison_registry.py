import json,shutil,time
from pathlib import Path
import model_bridge as b
from weighted_w2_common import BASE,save_json
p=BASE/'config/S05_EVALUATION_LOCK.json';old=b.read(p);oldhash=b.sha(p)
for suffix in ('.json','.sha256'):
 src=p.with_suffix(suffix);dest=p.with_name('S05_EVALUATION_LOCK_v1'+suffix);b.check(not dest.exists(),'Previous lock already preserved');shutil.copyfile(src,dest)
old['revision']=2;old['previous_lock_sha256']=oldhash;old['contrasts']+=['w1 minus proposed','w2 minus proposed','w2 minus proposed_no_consistency']
old['repair_reason']='Before any supplementary inference/score read, complete manual-required W1 vs Our and Table4 comparator-minus-reference directions; no training/config/budget changes.'
for x in old['code_files']:x['sha256']=b.sha(x['path'])
save_json(p,old);p.with_suffix('.sha256').write_text(b.sha(p)+'  '+p.name+'\n',encoding='ascii')
save_json(BASE/'preparation/EVALUATION_COMPARISON_REPAIR.json',{'time':time.strftime('%Y-%m-%dT%H:%M:%S'),'old_lock_sha256':oldhash,'new_lock_sha256':b.sha(p),'reason':old['repair_reason'],'evaluation_data_read':False,'training_configuration_changed':False,'added_contrasts':old['contrasts'][-3:]},exclusive=True)
print('EVALUATION_COMPARISONS_COMPLETE_PREREGISTERED')