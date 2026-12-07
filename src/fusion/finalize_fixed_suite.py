"""One-shot dependency chain: all fixed fits -> model lock -> test -> statistics.

No recurring automation, question, search or training retry is created. A failure
stops the chain and preserves logs. The global lock is generated only after all
70 model receipts, frozen U11 files, and post-lock code preflight pass.
"""
from runtime import *
import argparse,subprocess,traceback
import psutil


def main(dependent_pid,expected_u13_sha):
    check(sha(ROOT/'05_configs/u13_preregistration_lock.json')==expected_u13_sha,'U13 lock identity differs')
    preflight=read(ROOT/'01_inventory/postlock_evaluation_preflight.json')
    check(preflight['status']=='PASS' and preflight['test_access'] is False,'Post-lock synthetic preflight not passed')
    for rel,h in preflight['code_hashes'].items():check(sha(ROOT/rel)==h,'Post-lock code changed after preflight')
    path='01_inventory/finalization_job.json';check(not output(path).exists(),'Finalization job already exists')
    def status(state,**items):
        json_write(path,dict(status=state,dependent_pid=dependent_pid,
            u13_lock_sha256=expected_u13_sha,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**items))
    status('WAITING_FOR_ALL_FIXED_FITS',test_access=False)
    try:
        process=psutil.Process(dependent_pid)
        while True:
            core=read(ROOT/'01_inventory/pipeline_status.json')
            check(core['state']!='FAILED_STOP','Core failed; finalization stopped')
            u13path=ROOT/'01_inventory/u13_pipeline_status.json'
            if u13path.exists():
                direct=read(u13path);check(direct['state']!='FAILED_STOP','U13 failed; finalization stopped')
                if direct['state']=='U13_TRAINING_COMPLETE_TEST_SEALED':break
            check(process.is_running(),'Dependent training process exited without full success')
            time.sleep(5)
        check(sha(ROOT/'05_configs/u13_preregistration_lock.json')==expected_u13_sha,'U13 lock changed')
        status('FREEZING_ALL_MODELS',test_access=False)
        from final_lock import create_lock
        digest=create_lock()
        status('FINAL_LOCK_COMPLETE',test_access=False,final_lock_sha256=digest)
        command=[sys.executable,'-B',str(ROOT/'src/run_final_evaluation.py'),'--final-lock-sha',digest]
        with output('01_inventory/final_evaluation_stdout.log').open('x',encoding='utf-8') as stdout,\
             output('01_inventory/final_evaluation_stderr.log').open('x',encoding='utf-8') as stderr:
            child=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        check(child.returncode==0,'Post-lock evaluation stopped; inspect preserved failure logs')
        status('PREPARING_REPORT_DATA',test_access=True,final_lock_sha256=digest)
        from summarize_evaluation import main as report_data
        report_data(digest)
        status('COMPLETE_REPORT_AUTHORING_PENDING',test_access=True,final_lock_sha256=digest,
            retraining_allowed=False,new_searches=0)
    except Exception as exc:
        status('FAILED_STOP',error=repr(exc),traceback=traceback.format_exc());raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dependent-pid',type=int,required=True)
    p.add_argument('--u13-lock-sha',required=True);a=p.parse_args();main(a.dependent_pid,a.u13_lock_sha)
