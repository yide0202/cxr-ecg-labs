"""One dependent U13 job after the current core process, not a recurring automation.

This controller never freezes final models or opens test. It executes the already
registered 45-run U13 queue once and stops on any failed prerequisite/run.
"""
from runtime import *
import argparse,subprocess,traceback
import psutil


def main(core_pid,u13_lock_sha):
    check(len(u13_lock_sha)==64,'Expected U13 preregistration hash is required')
    lockpath=ROOT/'05_configs/u13_preregistration_lock.json'
    check(sha(lockpath)==u13_lock_sha,'U13 lock differs before dependent scheduling')
    from baselines_trainer import verify_u13_lock
    verify_u13_lock()
    record='01_inventory/u13_dependent_job.json'
    check(not output(record).exists(),'Dependent U13 job already exists; no duplicate launch')
    def status(state,**kwargs):
        json_write(record,dict(status=state,core_pid=core_pid,u13_lock_sha256=u13_lock_sha,
            time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),test_access=False,**kwargs))
    status('WAITING_FOR_CORE')
    try:
        process=psutil.Process(core_pid)
        while True:
            state=read(ROOT/'01_inventory/pipeline_status.json')
            check(state['test_access'] is False,'Premature test access')
            if state['state']=='CORE_TRAINING_COMPLETE_TEST_SEALED':break
            check(state['state']!='FAILED_STOP','Core fitting failed; U13 will not launch')
            check(process.is_running(),'Core process exited without successful completion; U13 refused')
            time.sleep(5)
        check(sha(lockpath)==u13_lock_sha,'U13 lock changed while waiting')
        verify_u13_lock()
        check(not output('01_inventory/u13_pipeline_status.json').exists(),'U13 already launched elsewhere')
        command=[sys.executable,'-B',str(ROOT/'src/u13_runner.py'),'--run']
        status('U13_RUNNING',command=command)
        with output('01_inventory/u13_fit_stdout.log').open('x',encoding='utf-8') as stdout,\
             output('01_inventory/u13_fit_stderr.log').open('x',encoding='utf-8') as stderr:
            child=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        check(child.returncode==0,'U13 queue failed; inspect preserved stderr/run manifest')
        check(read(ROOT/'01_inventory/u13_pipeline_status.json')['state']=='U13_TRAINING_COMPLETE_TEST_SEALED',
              'U13 child exited without complete fixed suite')
        status('COMPLETE_TEST_STILL_SEALED',exit_code=child.returncode)
    except Exception as exc:
        status('FAILED_STOP',error=repr(exc),traceback=traceback.format_exc());raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--core-pid',type=int,required=True)
    p.add_argument('--u13-lock-sha',required=True);a=p.parse_args();main(a.core_pid,a.u13_lock_sha)
