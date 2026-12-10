"""Passive Linux process/stack sampling around the unchanged SEEK CLI."""
import argparse, hashlib, importlib, json, os, sys, threading, time
from pathlib import Path

def proc_memory(pid, detailed=False):
    p=Path('/proc')/str(pid); row={'pid':pid}
    try:
        values={s.split(':',1)[0]:s.split(':',1)[1].strip() for s in (p/'status').read_text().splitlines() if ':' in s}
        row.update(rss_bytes=int(values.get('VmRSS','0 kB').split()[0])*1024,
                   ppid=int(values['PPid']),threads=int(values['Threads']))
        if detailed:
            try:
                sm={s.split(':',1)[0]:int(s.split(':',1)[1].split()[0])*1024
                    for s in (p/'smaps_rollup').read_text().splitlines()
                    if ':' in s and s.split(':',1)[1].strip().split()[0].isdigit()}
                row.update(pss_bytes=sm.get('Pss'),uss_bytes=sm.get('Private_Clean',0)+sm.get('Private_Dirty',0))
            except (OSError,ValueError,IndexError): row['pss_uss_unavailable']=True
        return row
    except (OSError,ValueError,KeyError): return None

def snapshot(pid, detailed=False):
    pending=[pid]; seen=set(); processes=[]
    while pending:
        current=pending.pop()
        if current in seen:continue
        seen.add(current); row=proc_memory(current,detailed)
        if row is not None:processes.append(row)
        try:
            for f in (Path('/proc')/str(current)/'task').glob('*/children'):
                try:pending.extend(int(x) for x in f.read_text().split())
                except (OSError,ValueError):pass
        except OSError:pass
    parent=next((r for r in processes if r['pid']==pid),{})
    return dict(parent_rss_bytes=parent.get('rss_bytes'),process_tree_rss_bytes=sum(r['rss_bytes'] for r in processes),
                process_count=len(processes),processes=processes,
                process_tree_pss_bytes=sum(r['pss_bytes'] for r in processes) if detailed and processes and all(r.get('pss_bytes') is not None for r in processes) else None,
                process_tree_uss_bytes=sum(r['uss_bytes'] for r in processes) if detailed and processes and all(r.get('uss_bytes') is not None for r in processes) else None)

def stack_metadata(source, thread_id):
    frame=sys._current_frames().get(thread_id); result=[]
    try:
        while frame is not None and len(result)<8:
            if str(Path(frame.f_code.co_filename).resolve())==str(source):
                arrays=[]; containers=[]
                for name,value in list(frame.f_locals.items())[:120]:
                    if type(value).__module__=='numpy' and type(value).__name__=='ndarray':
                        arrays.append(dict(name=name,shape=list(value.shape),dtype=str(value.dtype),bytes=int(value.nbytes)))
                    elif isinstance(value,(list,tuple,dict)):
                        containers.append(dict(name=name,type=type(value).__name__,length=len(value)))
                result.append(dict(function=frame.f_code.co_name,line=frame.f_lineno,
                                   arrays=arrays[:10],containers=containers[:10]))
            frame=frame.f_back
    finally:
        del frame
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--budget-seconds',type=float,required=True);p.add_argument('--diagnostics',type=Path,required=True)
    p.add_argument('algorithm_args',nargs=argparse.REMAINDER);args=p.parse_args()
    source=args.source.resolve(); expected=args.sha256
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:raise RuntimeError('Algorithm hash mismatch')
    if not Path('/proc/self/status').is_file():raise RuntimeError('Diagnostic training requires Linux /proc')
    dest=args.diagnostics.resolve();dest.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(source.parent));module=importlib.import_module(source.stem)
    if Path(module.__file__).resolve()!=source:raise RuntimeError('Unexpected imported module')
    default_budget=module._COMPUTE_RUN_LIMIT_SECONDS
    module._COMPUTE_RUN_LIMIT_SECONDS=float(args.budget_seconds)
    try:
        import psutil
        psutil_probe={'importable':True,'version':getattr(psutil,'__version__',None),
                      'parent_rss_probe_bytes':psutil.Process().memory_info().rss}
    except (ImportError,OSError) as e:psutil_probe={'importable':False,'error':type(e).__name__}
    started=time.monotonic(); main_thread=threading.get_ident(); stop=threading.Event()
    def emit(row):
        row={'elapsed_seconds':time.monotonic()-started,**row}
        with (dest/'resource_trace.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,default=str)+'\n')
    def algorithm_snapshot():
        caches={}
        for name in ['_COMPUTE_WEAK_BASIS_CACHE','_COMPUTE_LSTSQ_CACHE','_COMPUTE_DISPLAY_CACHE']:
            obj=getattr(module,name,None)
            if obj is not None:caches[name]=obj.report()
        raw=getattr(module,'_COMPUTE_LAST_RAW_REPORT',None) or {}
        return dict(stack=stack_metadata(source,main_thread),cache_reports=caches,
                    configured_pool_size=getattr(module,'_COMPUTE_POOL_SIZE',None),
                    last_dispatch={k:raw.get(k) for k in ['mode','requested_workers','workers','worker_pids','task_count','scheduling_reason','seconds','backend']})
    def sample_loop():
        tick=0
        while not stop.wait(1):
            try:
                tick+=1; row=dict(event='sample',**snapshot(os.getpid(),tick%10==0))
                if tick%5==0:row.update(algorithm_snapshot())
                emit(row)
            except Exception as e:emit(dict(event='observer_error',error=repr(e)))
    emit(dict(event='before_cli',**snapshot(os.getpid(),True)))
    thread=threading.Thread(target=sample_loop,daemon=True);thread.start();failed=True
    metadata=dict(source_sha256=expected,pid=os.getpid(),rss_sampling_seconds=1,
                  pss_uss_sampling_seconds=10,stack_sampling_seconds=5,
                  native_monitor_sampling_seconds=.05,psutil_probe=psutil_probe,
                  native_backend_note='Original code: psutil parent+children when successful; /proc parent-only fallback. Probe is recorded; no replacement of native monitor.',
                  original_budget_seconds=default_budget,effective_budget_seconds=args.budget_seconds,
                  algorithm_source_unchanged=True,numerical_functions_wrapped=False,
                  optional_stage_monitor_installed=False,observer_overhead_included_in_native_time=True,
                  affinity=sorted(os.sched_getaffinity(0)))
    (dest/'observer_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    argv=args.algorithm_args[1:] if args.algorithm_args[:1]==['--'] else args.algorithm_args
    sys.argv=[str(source),*argv]
    try:
        module._cli_main();failed=False
    finally:
        stop.set();thread.join(timeout=30)
        emit(dict(event='after_cli_before_pool_cleanup',**snapshot(os.getpid(),True),**algorithm_snapshot()))
        dispatch=list(getattr(module,'_COMPUTE_DISPATCH_STATS',[]))
        (dest/'final_dispatch_history.json').write_text(json.dumps(dispatch,indent=2,default=str),encoding='utf-8')
        module._compute_shutdown_pool(abort=failed)
        emit(dict(event='after_pool_cleanup',**snapshot(os.getpid(),True)))
        unchanged=hashlib.sha256(source.read_bytes()).hexdigest()==expected
        (dest/'observer_completion.json').write_text(json.dumps(dict(completed=not failed,
             source_unchanged=unchanged,dispatch_history_is_last_at_most_256_records=True),indent=2),encoding='utf-8')
        if not unchanged:raise RuntimeError('Algorithm source changed')

if __name__=='__main__':main()
