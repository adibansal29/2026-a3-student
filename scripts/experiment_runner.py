"""Sequential, resumable offline jobs with immutable provenance and CPU/time caps.

Commands are argument lists, never shell strings. Each attempt owns an isolated
directory. Completed result/artifact bytes are verified before reuse. This is
execution tooling; it does not prescribe or launch a LambdaMART search.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
import tempfile
import time


def _hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(4*1024*1024):
            digest.update(block)
    return digest.hexdigest()


def _write(path,value):
    path=Path(path)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                                         prefix=path.name+'.',suffix='.partial',delete=False) as stream:
            temporary=Path(stream.name)
            json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
        # Windows readers briefly deny rename/delete sharing. Keep the old
        # complete state visible and retry the atomic replacement after release.
        for attempt in range(51):
            try:
                os.replace(temporary,path)
                break
            except PermissionError:
                if attempt==50:
                    raise
                time.sleep(.02)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _local(root,name):
    path=PurePosixPath(name)
    if not name or '\\' in name or ':' in name or path.is_absolute() or '..' in path.parts or str(path)!=name:
        raise ValueError(f'unsafe relative path: {name}')
    result=(root/name).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f'nonlocal path: {name}')
    return result


@contextmanager
def _lock(path):
    with Path(path).open('a+b') as stream:
        if stream.tell()==0:
            stream.write(b'0');stream.flush()
        stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('experiment is already running') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=='nt':
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def _stop(process):
    if process.poll() is not None:
        return
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL,check=False)
    else:
        try:
            os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def _positive(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>0


def run_experiment(config_path, *, root=None, max_jobs=None, retry_failed=False):
    root=Path(root or Path(__file__).resolve().parents[1]).resolve()
    config=json.loads(Path(config_path).read_text(encoding='utf-8'))
    if config.get('version')!=1 or not isinstance(config.get('threads'),int) or isinstance(config['threads'],bool) or not 1<=config['threads']<=4:
        raise ValueError('version 1 and one to four CPU threads are required')
    if not _positive(config.get('budget_seconds')):
        raise ValueError('a positive finite invocation budget is required')
    if max_jobs is not None and (not isinstance(max_jobs,int) or max_jobs<1):
        raise ValueError('max_jobs must be positive')
    run_dir=_local(root,config['out_dir'])
    if PurePosixPath(config['out_dir']).parts[0] not in ['runs','experiments'] or run_dir==root:
        raise ValueError('experiment output must be under runs/ or experiments/')
    jobs=config.get('jobs',[])
    if not jobs or len({j['id'].casefold() for j in jobs})!=len(jobs):
        raise ValueError('jobs must have unique IDs')
    for job in jobs:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',job['id']):
            raise ValueError('invalid job ID')
        if not _positive(job['timeout_seconds']) or not isinstance(job['argv'],list) or not job['argv'] or not all(isinstance(v,str) for v in job['argv']):
            raise ValueError('each job needs argv and a positive timeout')
        for name in [job['result'],*job.get('artifacts',[])]:
            _local(run_dir,name)
    inputs={}
    for name,expected in config.get('inputs',{}).items():
        actual=_hash(_local(root,name))
        if actual!=expected:
            raise ValueError(f'input checksum changed: {name}')
        inputs[name]=actual
    sources={name:_hash(_local(root,name)) for name in config['sources']}
    payload={'config':config,'inputs':inputs,'sources':sources}
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    run_dir.mkdir(parents=True,exist_ok=True)
    state_path=run_dir/'state.json'
    with _lock(run_dir/'run.lock'):
        if state_path.exists():
            state=json.loads(state_path.read_text())
            if state['fingerprint']!=fingerprint:
                raise ValueError('configuration, inputs, or source changed; use a new run directory')
        else:
            if (run_dir/'jobs').exists() or (run_dir/'manifest.json').exists():
                raise ValueError('unrecognized incomplete experiment directory')
            _write(run_dir/'manifest.json',{**payload,'fingerprint':fingerprint,
                   'created_at_utc':datetime.now(timezone.utc).isoformat(),
                   'python':sys.version,'platform':sys.platform,'concurrency':1,
                   'memory_limit':'not enforced locally; worker must record peak process memory'})
            for name in sources:
                target=run_dir/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(_local(root,name).read_bytes())
            state={'fingerprint':fingerprint,'status':'pending',
                   'jobs':{j['id']:{'status':'pending','attempts':0} for j in jobs}}
            _write(state_path,state)
        for item in state['jobs'].values():
            if item['status']=='complete':
                for name,expected in item['checksums'].items():
                    file=_local(run_dir,name)
                    if not file.is_file() or _hash(file)!=expected:
                        raise ValueError(f'completed job checksum mismatch: {name}')
        started=time.monotonic();launched=0
        env=dict(os.environ)
        for variable in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
            env[variable]=str(config['threads'])
        env['PYTHONHASHSEED']=str(config.get('seed',0))
        env['PYTHONUNBUFFERED']='1'
        env['PYTHONPATH']=str(root)+os.pathsep+env.get('PYTHONPATH','')
        for job in jobs:
            item=state['jobs'][job['id']]
            if item['status']=='complete' or (item['status'] in ['failed','timed_out'] and not retry_failed):
                continue
            remaining=config['budget_seconds']-(time.monotonic()-started)
            if remaining<=0 or (max_jobs is not None and launched>=max_jobs):
                break
            launched+=1;item['attempts']+=1
            attempt=run_dir/'jobs'/job['id']/f'attempt-{item["attempts"]:03d}'
            attempt.mkdir(parents=True,exist_ok=False)
            replacements={'{root}':str(root),'{run_dir}':str(run_dir),'{job_dir}':str(attempt),'{python}':sys.executable}
            command=[]
            for argument in job['argv']:
                for token,value in replacements.items():
                    argument=argument.replace(token,value)
                command.append(argument)
            item.update(status='running',command=command,started_at_utc=datetime.now(timezone.utc).isoformat())
            state['status']='running'
            _write(state_path,state)
            t=time.monotonic();process=None
            try:
                with (attempt/'stdout.log').open('wb') as log:
                    process=subprocess.Popen(command,cwd=attempt,env=env,stdout=log,stderr=subprocess.STDOUT,
                          creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0,
                          start_new_session=os.name!='nt')
                    process.wait(timeout=min(job['timeout_seconds'],remaining))
                item['exit_code']=process.returncode
                if process.returncode!=0:
                    item['status']='failed'
                else:
                    for name,expected in sources.items():
                        if _hash(_local(root,name))!=expected:
                            raise ValueError(f'source changed during job: {name}')
                    result=_local(attempt,job['result'])
                    metrics=json.loads(result.read_text(),parse_constant=lambda value:(_ for _ in ()).throw(ValueError('nonfinite result')))
                    if not isinstance(metrics,dict):
                        raise ValueError('result must be a JSON object')
                    json.dumps(metrics,allow_nan=False)  # Also rejects overflow such as 1e999.
                    files=[result,*[_local(attempt,p) for p in job.get('artifacts',[])]]
                    item.update(status='complete',result_path=result.relative_to(run_dir).as_posix(),
                        artifact_paths=[p.relative_to(run_dir).as_posix() for p in files[1:]],
                        checksums={p.relative_to(run_dir).as_posix():_hash(p) for p in files})
            except subprocess.TimeoutExpired:
                _stop(process);item.update(status='timed_out',exit_code=process.returncode)
            except (KeyboardInterrupt,SystemExit):
                if process is not None:
                    _stop(process)
                item['status']='interrupted';_write(state_path,state)
                raise
            except Exception as exc:
                if process is not None:
                    _stop(process)
                item.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            item.update(seconds=time.monotonic()-t,finished_at_utc=datetime.now(timezone.utc).isoformat())
            _write(state_path,state)
        statuses=[v['status'] for v in state['jobs'].values()]
        state['status']='complete' if all(s=='complete' for s in statuses) else ('failed' if any(s in ['failed','timed_out'] for s in statuses) else 'partial')
        state['last_invocation_seconds']=time.monotonic()-started
        _write(state_path,state)
    return state


def query_fold_ids(qids,k=5,seed=0):
    import numpy as np
    from harness.cv import grouped_kfold
    names=list(dict.fromkeys(np.asarray(qids).tolist()))
    assigned=np.empty(len(names),dtype=np.int64)
    for fold,(_,validation) in enumerate(grouped_kfold(names,k=k,seed=seed)):
        assigned[validation]=fold
    return names,assigned


def summarize_folds(folds):
    import numpy as np
    if not folds or len({f['fold'] for f in folds})!=len(folds):
        raise ValueError('nonempty, unique fold records are required')
    result={'fold_count':len(folds),'folds':folds,'train_mean':{},'validation_mean':{},
            'validation_std_ddof1':{},'validation_train_ratio':{}}
    for metric in ['ndcg@10','map@10']:
        tr=np.array([f['train'][metric] for f in folds],dtype=float)
        va=np.array([f['validation'][metric] for f in folds],dtype=float)
        if not np.isfinite(tr).all() or not np.isfinite(va).all() or np.any((tr<0)|(tr>1)|(va<0)|(va>1)):
            raise ValueError('invalid ranking metric')
        result['train_mean'][metric]=float(tr.mean())
        result['validation_mean'][metric]=float(va.mean())
        result['validation_std_ddof1'][metric]=float(va.std(ddof=1)) if len(va)>1 else None
        result['validation_train_ratio'][metric]=float(va.mean()/tr.mean()) if tr.mean()!=0 else None
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--max-jobs',type=int)
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args()
    result=run_experiment(args.config,max_jobs=args.max_jobs,retry_failed=args.retry_failed)
    print(json.dumps(result,indent=2))
    if result['status']=='failed':
        raise SystemExit(1)


if __name__=='__main__':
    main()
