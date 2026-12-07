from pathlib import Path
import json,csv,hashlib
W=Path(__file__).resolve().parent
D=json.loads((W/'development/development_summary.json').read_text(encoding='utf-8'))
S=json.loads((W/'supplementary/supplementary_stats.json').read_text(encoding='utf-8'))
assert D['status']==S['status']=='PASS' and D['all_sources_unchanged'] and S['sources_unchanged_after']
keys=['train','validation','test','supplementary','excluded'];N=[5416,418,251,3503,842]
heads=['Characteristic','Training','Validation','Internal','Supplementary','Excluded']
counts=[D['cohorts'][k]['counts']for k in keys[:3]]+[S['summary'][k]for k in keys[3:]]
rows=[heads,['Admissions, n']+[f'{n:,}'for n in N],['Unique patients, n']+[f'{x["patients"]:,}'for x in counts]]
fmt=lambda n,den,dec=1:f'{n:,}\n({100*n/den:.{dec}f}%)'
rows.append(['Deaths, n (%)']+[fmt(x['deaths'],n,2)for x,n in zip(counts,N)])
def cont(label,dev,sup,dec=0):
 vals=[D['cohorts'][k]['continuous'][dev]for k in keys[:3]]+[S['summary'][k][sup]for k in keys[3:]]
 assert all(x.get('missing_n',x.get('missing'))==0 for x in vals)
 rows.append([label]+[f'{x["median"]:.{dec}f}\n[{x["q1"]:.{dec}f}, {x["q3"]:.{dec}f}]'for x in vals])
def cats(label,dev,sup,level):
 vals=[D['cohorts'][k]['categorical'][dev]['levels'][level]['n']for k in keys[:3]]+[S['summary'][k][sup]['categories'][level]['n']for k in keys[3:]]
 rows.append([label]+[fmt(n,den)for n,den in zip(vals,N)])
cont('Age, years','age','age_deidentified_years')
cats('Female, n (%)','gender','gender','F');cats('Male, n (%)','gender','gender','M')
rows.append(['Admission type, n (%)']+['']*5)
names={'AMBULATORY OBSERVATION':'Ambulatory observation','DIRECT EMER.':'Direct emer.','DIRECT OBSERVATION':'Direct observation','ELECTIVE':'Elective','EU OBSERVATION':'EU observation','EW EMER.':'EW emer.','OBSERVATION ADMIT':'Observation admit','SURGICAL SAME DAY ADMISSION':'Surgical same-day admission','URGENT':'Urgent'}
for key,label in names.items():
 rows.append([label]+[fmt(D['cohorts'][k]['categorical']['admission_type']['levels'][key]['n'],n)for k,n in zip(keys[:3],N[:3])]+['—','—'])
rows.append(['Admission type unavailable, n','0','0','0','3,503','842'])
cats('CXR AP, n (%)','view_position','cxr_view','AP');cats('CXR PA, n (%)','view_position','cxr_view','PA')
cont('Observed laboratory variables / 50','labs_observed_count','observed_labs_count_of_50')
cont('Anchor after admission, h','anchor_hours','eligibility_anchor_hours',2)
# All variables above other than unavailable admission type are fully observed; explicit note supplies zero counts.
profile_note='Values are median [Q1, Q3] or n (% of all admissions in each column); patient counts are distinct individuals. Age follows MIMIC deidentification. AP and PA denote anteroposterior and posteroanterior CXR views. Admission type was not recorded in the supplementary extracts (—); all other reported characteristics have zero unavailable records. Laboratory counts use 50 fixed analytes before imputation. Excluded anchors denote eligibility screening, not prediction. Seventy-three patients contributed different admissions to both included and excluded groups.'
# Independent key pairing for every analyte, without reliance on row order.
dlab=list(csv.DictReader((W/'development/development_lab_availability.csv').open(encoding='utf-8-sig')))
slab=list(csv.DictReader((W/'supplementary/supplementary_per_analyte_counts.csv').open(encoding='utf-8-sig')))
lookup={(x['split'],int(x['itemid'])):x for x in dlab};sl={(x['cohort'],int(x['itemid'])):x for x in slab}
order=sorted([x for x in slab if x['cohort']=='supplementary'],key=lambda x:int(x['feature_order']))
labrows=[['Laboratory variable']+[f'{s}\nN = {n:,}'for s,n in zip(heads[1:],N)]]
labdata=[]
for x in order:
 item=int(x['itemid']);label=x['feature_name'].replace('Asparate Aminotransferase','Aspartate Aminotransferase');row=[label];record={'itemid':item,'source_name':x['feature_name'],'display_name':label,'cells':{}}
 for k,n in zip(keys,N):
  y=lookup[k,item] if k in keys[:3] else sl[k,item]
  observed=int(y.get('observed_n',y.get('observed_admissions')));missing=int(y.get('missing_n',y.get('missing_admissions')))
  denom=int(y.get('admissions',y.get('denominator_admissions')));assert denom==n and observed+missing==n
  if k in keys[:3]:assert y['feature_name']==x['feature_name']
  row.append(f'{observed:,} ({observed/n*100:.1f}%)\n{missing:,} missing')
  record['cells'][k]={'observed_n':observed,'missing_n':missing,'N':n,'pct':observed/n*100}
 labrows.append(row);labdata.append(record)
assert len(labrows)==51 and len({x['display_name']for x in labdata})==50
labnote='Each cell gives observed admissions n (% of column N), followed by missing admissions, for one of 50 fixed analytes before imputation. Availability follows the original time and unit rules. Missing denotes no eligible value at the admission’s anchor; it is distinct from unavailable cohort metadata in Table A15.'
output={'cohort_order':keys,'denominators':N,'table_A15':rows,'A15_note':profile_note,'table_A16':labrows,'A16_note':labnote,'lab_details':labdata,'admission_type_labels':names,'method':{'continuous':'median [Q1,Q3], linear quantiles','categorical':'n (% total admissions)','patient_counts':'distinct subjects per group; supplementary and excluded overlap in 73 subjects','unavailable':'not estimated; admission_type supplementary/excluded absent from saved extracts','no_p_values':True,'no_new_cohort':True,'no_training':True}}
(W/'table_data.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
for name,rr in [('table_A15.csv',rows),('table_A16.csv',labrows)]:
 with (W/name).open('w',encoding='utf-8-sig',newline='')as f:csv.writer(f).writerows(rr)
print('Prepared TableA15',len(rows)-1,'rows; TableA16',len(labrows)-1,'rows. All 250 observed+missing pairs equal denominators.')
