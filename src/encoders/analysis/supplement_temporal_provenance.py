"""Retrospective provenance supplement; never rewrites locked run evidence."""
import json,time,xml.etree.ElementTree as ET
from src.data.features_checks import ROOT,digest
from src.training.run_temporal_labs import once

def main():
    paths=['src/data/rebuild_ecg_g3.py','src/data/ecg_pipeline.py','src/data/ecg_batch_read.py',
        'src/data/ecg_reader.py','src/data/ecg_preprocessing.py','src/data/u08_audit.py',
        'src/data/labs_revision.py','src/training/trainer.py','tests/test_dataset.py',
        'tests/test_dataset_g3.py','src/data/tri_modal_dataset.py','src/data/tri_modal_dataset_g3.py',
        'src/data/dataloader_factory.py','src/data/dataloader_factory_g3.py',
        '01_inventory/u09/g5_recheck/dataset_g3_tests.xml',
        '03_processed/ecg/v2_g3/u06_manifest.json','05_configs/imaging_g3_seed_plan.json']
    xml=ET.parse(ROOT/'01_inventory/u09/g5_recheck/dataset_g3_tests.xml').getroot()
    suites=[xml] if xml.tag=='testsuite' else list(xml.iter('testsuite'))
    counts={k:sum(int(s.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
    plan=json.loads((ROOT/'05_configs/imaging_g3_seed_plan.json').read_text())
    assert digest(ROOT/'tests/test_dataset_g3.py')==plan['source_hashes']['tests/test_dataset_g3.py']
    result={'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'record_type':'retrospective attribution supplement, not a contemporaneous execution log',
        'source_and_evidence_sha256':{p:digest(ROOT/p) for p in paths},
        'original_test_xml_counts':counts,'current_g3_test_source_matches_pretraining_plan':True,
        'reproduction_command':'python -m pytest tests/test_dataset_g3.py -q --junitxml=PATH_TO_NEW_AUDIT_XML',
        'command_classification':'Reconstructed reproduction command, not claimed as the exact captured original invocation.',
        'limitations':['Imported ECG preprocessing dependency hashes were recorded retrospectively. They cannot retroactively prove execution-time bytes.',
            'JUnit counts are bound to this supplement now; no original runner stdout/command signature was recovered or invented.'],
        'data_or_training_code_changed':False,'preprocessing_or_tests_rerun':False}
    once(ROOT/'01_inventory/u09/g5_recheck/g3_provenance_supplement.json',json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({'status':'SUPPLEMENT_RECORDED','counts':counts}),flush=True)

if __name__=='__main__':main()
