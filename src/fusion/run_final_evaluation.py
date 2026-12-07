"""Explicit post-lock test opening and fixed evaluation, with no training code path."""
from runtime import *
import argparse,traceback


def main(expected_sha):
    from final_lock import require_final_lock
    require_final_lock(expected_sha)
    registry=read(ROOT/'01_inventory/input_registry.json');install_guard(registry['allowed_main_reads'])
    path='01_inventory/final_evaluation_pipeline_status.json'
    if output(path).exists():
        prior=read(ROOT/path)
        check(prior['status']=='COMPLETE' and prior['final_lock_sha256']==expected_sha,
              'Prior interrupted or failed test pipeline requires explicit review; no automatic rerun')
        from final_test_evaluation import load_evaluation_index
        load_evaluation_index(expected_sha)
        print('FINAL_EVALUATION_ALREADY_COMPLETE_NO_INFERENCE',flush=True);return
    def status(state,**items):
        json_write(path,dict(status=state,final_lock_sha256=expected_sha,
            time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),model_selection=False,**items))
    try:
        from final_test_data import prepare_test_data,build_test_features
        from final_test_evaluation import evaluate_final_test
        from final_statistics import run
        status('POSTLOCK_TEST_DATA');prepare_test_data(expected_sha)
        status('POSTLOCK_TEST_FEATURES');build_test_features(expected_sha)
        status('FIXED_TEST_INFERENCE');evaluate_final_test(expected_sha)
        status('STEP81_PAIRED_STATISTICS');run(expected_sha)
        require_final_lock(expected_sha)
        status('COMPLETE',new_optimizer_steps=0,test_designation='historically exposed internal test')
        print('FINAL_FIXED_EVALUATION_COMPLETE_NO_RETRAINING',flush=True)
    except Exception as exc:
        status('FAILED_STOP',error=repr(exc),traceback=traceback.format_exc());raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--final-lock-sha',required=True)
    main(parser.parse_args().final_lock_sha)
