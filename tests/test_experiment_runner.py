"""Real subprocess tests for resume, isolation, budgets, and provenance."""
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path

import pytest


def runner():
    assert importlib.util.find_spec('scripts.experiment_runner'), 'experiment runner is missing'
    return importlib.import_module('scripts.experiment_runner')


WORKER = '''import argparse,json,os,pathlib,sys,time
p=argparse.ArgumentParser()
p.add_argument('--sleep',type=float,default=0)
p.add_argument('--fail-once')
a=p.parse_args()
if a.fail_once:
    marker=pathlib.Path(a.fail_once)
    if not marker.exists():
        marker.write_text('failed once')
        sys.exit(3)
time.sleep(a.sleep)
pathlib.Path('model.bin').write_bytes(b'trained artifact')
pathlib.Path('metrics.json').write_text(json.dumps({'value':.75,'threads':os.environ['OMP_NUM_THREADS'],'cwd':os.getcwd()}))
'''


def project(tmp_path, jobs=None):
    (tmp_path/'worker.py').write_text(WORKER)
    (tmp_path/'input.txt').write_bytes(b'allowed input\n')
    config={'version':1,'out_dir':'runs/search','threads':2,'budget_seconds':30,
            'sources':['worker.py'],'inputs':{'input.txt':hashlib.sha256(b'allowed input\n').hexdigest()},
            'jobs':jobs or [{'id':n,'argv':['{python}','{root}/worker.py'],'timeout_seconds':10,
                            'result':'metrics.json','artifacts':['model.bin']} for n in ['one','two']]}
    path=tmp_path/'experiment.json';path.write_text(json.dumps(config))
    return path


def test_resume_skips_verified_completed_jobs_and_honors_invocation_job_limit(tmp_path):
    module=runner();config=project(tmp_path)
    first=module.run_experiment(config,root=tmp_path,max_jobs=1)
    assert first['status']=='partial' and first['jobs']['one']['status']=='complete'
    assert first['jobs']['two']['status']=='pending'
    result=tmp_path/'runs/search'/first['jobs']['one']['result_path']
    before=result.read_bytes(),result.stat().st_mtime_ns
    data=json.loads(result.read_text())
    assert data['threads']=='2' and Path(data['cwd']).is_relative_to(tmp_path/'runs/search/jobs/one')
    second=module.run_experiment(config,root=tmp_path)
    assert second['status']=='complete' and second['jobs']['two']['status']=='complete'
    assert (result.read_bytes(),result.stat().st_mtime_ns)==before
    assert second['jobs']['one']['attempts']==1


@pytest.mark.parametrize('target',['input.txt','worker.py','experiment.json'])
def test_resume_refuses_changed_inputs_source_or_configuration(tmp_path,target):
    module=runner();config=project(tmp_path)
    module.run_experiment(config,root=tmp_path,max_jobs=1)
    path=tmp_path/target
    if target.endswith('.json'):
        obj=json.loads(path.read_text());obj['threads']=1;path.write_text(json.dumps(obj))
    else:
        path.write_text(path.read_text()+'\n# changed\n')
    with pytest.raises(ValueError):
        module.run_experiment(config,root=tmp_path)


def test_resume_detects_a_modified_saved_model_instead_of_reusing_it(tmp_path):
    module=runner();config=project(tmp_path)
    first=module.run_experiment(config,root=tmp_path,max_jobs=1)
    artifact=tmp_path/'runs/search'/first['jobs']['one']['artifact_paths'][0]
    artifact.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='checksum'):
        module.run_experiment(config,root=tmp_path)


def test_timeout_is_recorded_and_does_not_prevent_the_next_job(tmp_path):
    jobs=[{'id':'slow','argv':['{python}','{root}/worker.py','--sleep','5'],'timeout_seconds':.2,
           'result':'metrics.json','artifacts':['model.bin']},
          {'id':'fast','argv':['{python}','{root}/worker.py'],'timeout_seconds':10,
           'result':'metrics.json','artifacts':['model.bin']}]
    result=runner().run_experiment(project(tmp_path,jobs),root=tmp_path)
    assert result['status']=='failed'
    assert result['jobs']['slow']['status']=='timed_out'
    assert result['jobs']['fast']['status']=='complete'


def test_retry_preserves_failure_logs_and_records_a_new_attempt(tmp_path):
    jobs=[{'id':'retry','argv':['{python}','{root}/worker.py','--fail-once','{run_dir}/marker'],
           'timeout_seconds':10,'result':'metrics.json','artifacts':['model.bin']}]
    module=runner();path=project(tmp_path,jobs)
    first=module.run_experiment(path,root=tmp_path)
    assert first['jobs']['retry']['status']=='failed' and first['jobs']['retry']['exit_code']==3
    result=module.run_experiment(path,root=tmp_path,retry_failed=True)
    assert result['status']=='complete' and result['jobs']['retry']['attempts']==2
    assert (tmp_path/'runs/search/jobs/retry/attempt-001/stdout.log').is_file()
    assert (tmp_path/'runs/search/jobs/retry/attempt-002/stdout.log').is_file()


@pytest.mark.parametrize('field,value',[('threads',0),('threads',5),('budget_seconds',0),('out_dir','submission')])
def test_invalid_budgets_or_protected_output_paths_are_rejected(tmp_path,field,value):
    module=runner();path=project(tmp_path)
    obj=json.loads(path.read_text());obj[field]=value;path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        module.run_experiment(path,root=tmp_path)


def test_query_grouping_and_sample_standard_deviation_follow_the_reporting_contract():
    module=runner()
    names,assigned=module.query_fold_ids(['a','a','b','c','c','d'],k=2,seed=0)
    assert names==['a','b','c','d'] and assigned.tolist()==[1,0,0,1]
    assert module.query_fold_ids(['a','a','b','c','c','d'],k=2,seed=0)[1].tolist()==[1,0,0,1]
    folds=[{'fold':0,'train':{'ndcg@10':.4,'map@10':.2},'validation':{'ndcg@10':.3,'map@10':.1}},
           {'fold':1,'train':{'ndcg@10':.6,'map@10':.4},'validation':{'ndcg@10':.5,'map@10':.3}}]
    summary=module.summarize_folds(folds)
    assert summary['validation_mean']['ndcg@10']==pytest.approx(.4)
    assert summary['validation_std_ddof1']['ndcg@10']==pytest.approx(.1414213562373095)
    assert summary['validation_train_ratio']['ndcg@10']==pytest.approx(.8)
    assert summary['validation_train_ratio']['map@10']==pytest.approx(2/3)


def test_zero_training_metric_has_an_undefined_ratio_rather_than_nan_or_infinity():
    module=runner()
    fold={'fold':0,'train':{'ndcg@10':0.,'map@10':0.},'validation':{'ndcg@10':.5,'map@10':.2}}
    result=module.summarize_folds([fold])
    assert result['validation_train_ratio']['ndcg@10'] is None
    assert result['validation_std_ddof1']['ndcg@10'] is None


def test_nonfinite_numeric_json_results_are_failed_not_cached_as_success(tmp_path):
    module=runner();path=project(tmp_path)
    worker=tmp_path/'worker.py'
    worker.write_text(WORKER+"\npathlib.Path('metrics.json').write_text('{\"value\":1e999}')\n")
    result=module.run_experiment(path,root=tmp_path,max_jobs=1)
    assert result['jobs']['one']['status']=='failed'


def test_source_edits_during_a_job_invalidate_the_result(tmp_path):
    module=runner();path=project(tmp_path)
    worker=tmp_path/'worker.py'
    worker.write_text(WORKER+"\npathlib.Path(__file__).write_bytes(pathlib.Path(__file__).read_bytes()+b'\\n# changed')\n")
    result=module.run_experiment(path,root=tmp_path,max_jobs=1)
    assert result['jobs']['one']['status']=='failed'
    assert 'source changed' in result['jobs']['one']['error']


def test_invocation_budget_stops_before_launching_another_job(tmp_path):
    module=runner();path=project(tmp_path)
    config=json.loads(path.read_text());config['budget_seconds']=.2
    config['jobs'][0]['argv']+=['--sleep','5'];path.write_text(json.dumps(config))
    result=module.run_experiment(path,root=tmp_path)
    assert result['jobs']['one']['status']=='timed_out'
    assert result['jobs']['two']['status']=='pending'


def test_concurrent_invocation_cannot_write_the_same_experiment(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import time
    module=runner();path=project(tmp_path)
    config=json.loads(path.read_text());config['jobs'][0]['argv']+=['--sleep','1']
    path.write_text(json.dumps(config))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(module.run_experiment,path,root=tmp_path,max_jobs=1)
        state=tmp_path/'runs/search/state.json';deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            try:
                snapshot=json.loads(state.read_text())
            except (FileNotFoundError,PermissionError):
                # An atomic replacement can briefly deny reads on Windows.
                snapshot=None
            if snapshot is not None and snapshot['jobs']['one']['status']=='running':
                break
            time.sleep(.01)
        else:
            raise AssertionError('first invocation never reached running state')
        assert snapshot['status']=='running'
        with pytest.raises(RuntimeError,match='already running'):
            module.run_experiment(path,root=tmp_path)
        assert future.result()['jobs']['one']['status']=='complete'


def test_atomic_status_update_survives_a_brief_concurrent_reader(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    module=runner();path=tmp_path/'status.json';path.write_text('{"old":true}')
    started=threading.Event()
    def update():
        started.set()
        module._write(path,{'new':True})
    with ThreadPoolExecutor(max_workers=1) as pool:
        with path.open('rb'):
            future=pool.submit(update)
            assert started.wait(3)
            time.sleep(.1)
        future.result(timeout=3)
    assert json.loads(path.read_text())=={'new':True}
    assert not list(tmp_path.glob('*.partial'))


def test_invalid_status_serialization_keeps_previous_state_and_cleans_its_temporary_file(tmp_path):
    module=runner();path=tmp_path/'status.json';path.write_bytes(b'{"old":true}')
    with pytest.raises(ValueError):
        module._write(path,{'value':float('nan')})
    assert path.read_bytes()==b'{"old":true}' and not list(tmp_path.glob('*.partial'))
