"""Fresh forward-only source encoders; source and code identity locked before cache build."""
from runtime import *
import traceback

def main():
    registry=read(ROOT/'01_inventory/input_registry.json')
    install_guard(registry['allowed_main_reads'])
    verify_u11();verify_protected()
    source_files=['src/build_formal_features.py','src/explore_runtime.py','src/feature_cache.py',
        'src/encoders.py','src/data_access.py','src/cache_integrity.py','src/evaluator.py']
    source_files += sorted(str(p.relative_to(ROOT)).replace('\\','/') for p in (ROOT/'src/vendor').iterdir() if p.is_file())
    identity=dict(input_registry_sha256=sha(ROOT/'01_inventory/input_registry.json'),
        files={p:sha(ROOT/p) for p in source_files},fresh_extraction=True,test_access=False,
        training=False,source_roles=['C2','E0','Labs'],seeds=SEEDS)
    lock=output('05_configs/formal_cache_build_lock.json')
    check(not lock.exists(),'Cache build already registered; inspect previous status instead of rerunning')
    json_write(lock,identity,exclusive=True)
    try:
        json_write('01_inventory/feature_cache_status.json',dict(status='RUNNING',started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),test_access=False))
        from feature_cache import build_features
        build_features()
        for p,h in identity['files'].items():check(sha(ROOT/p)==h,'Cache build code changed: '+p)
        verify_u11();verify_protected()
        json_write('01_inventory/feature_cache_status.json',dict(status='COMPLETE',completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'),test_access=False,encoders=15))
    except Exception as e:
        json_write('01_inventory/feature_cache_status.json',dict(status='FAILED_STOP',error=repr(e),traceback=traceback.format_exc(),test_access=False))
        raise

if __name__=='__main__':main()
