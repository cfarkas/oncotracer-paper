#!/usr/bin/env python3
"""Run the audited 30-fit strategy comparison without modifying the published figure."""
import argparse,fcntl,os,subprocess,sys,time,traceback
from retraining_common import *
SCRIPTS=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='cuda:0');p.add_argument('--max-steps',type=int,default=15000)
    p.add_argument('--batch-size',type=int,default=128);p.add_argument('--mixtures',type=int,default=48)
    p.add_argument('--skip-preparation',action='store_true');a=p.parse_args()
    if min(a.workers,a.threads,a.batch_size,a.mixtures)<1 or a.max_steps<250:p.error('Invalid resource settings')
    initialize();lock=(BASE/'.pipeline.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('This experiment is already running')
    launch=dict(started_at=now(),pid=os.getpid(),configuration=vars(a),python=sys.executable,
        code=[stamp(SCRIPTS/n) for n in ['retraining_common.py','15_prepare_retraining.py','16_train_coverage_robust.py','17_run_retraining.py','18_summarize_retraining.py']],
        GPU_memory_fraction=.33,models=30,synthetic_epoch_minibatches=250,figure4_changed=False)
    write_json(BASE/'training_launch.json',launch)
    write_json(ROOT/'blood_menet/current_experiment.json',dict(updated_at=now(),experiment=str(BASE),status_file=str(BASE/'status.json'),launch_file=str(BASE/'training_launch.json'),baseline_report=str(BASE/'baseline/figures/training_and_confusion_matrices.pdf'),figure4_changed=False))
    children=[];commands=[]
    def execute(command,filename):
        for item in launch['code']:verify(item)
        commands.append(command)
        with (BASE/'logs'/filename).open('a') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT);children.append(child)
            write_json(BASE/'pipeline_processes.json',dict(updated_at=now(),runner_pid=os.getpid(),children=[c.pid for c in children if c.poll() is None],commands=commands))
            print('Started',filename,'PID',child.pid,flush=True)
            code=child.wait()
        if code:raise RuntimeError(filename+' exited '+str(code))
    try:
        status('scientific_checks',runner_pid=os.getpid())
        execute([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-p','test_*blood_models.py'],'scientific_tests.log')
        if not a.skip_preparation:
            status('preparing_references',runner_pid=os.getpid())
            execute([sys.executable,'-u',str(SCRIPTS/'15_prepare_retraining.py'),'--workers',str(a.workers)],'preparation.log')
        prep=json.loads((BASE/'provenance/references.json').read_text());verify(prep['script']);verify(prep['common'])
        for item in prep['outputs']:verify(item)
        options=['--device',a.device,'--threads',str(a.threads),'--max-steps',str(a.max_steps),'--batch-size',str(a.batch_size),'--mixtures',str(a.mixtures)]
        execute([sys.executable,'-u',str(SCRIPTS/'16_train_coverage_robust.py'),*options],'model_training.log')
        write_json(BASE/'provenance/pipeline.json',dict(status='complete',completed_at=now(),launch=launch,commands=commands,
            decision=stamp(BASE/'publication_decision.json'),diagnostics=stamp(BASE/'provenance/diagnostics.json'),figure4_changed=False))
    except BaseException as error:
        status('failed',error=repr(error),runner_pid=os.getpid(),active_children=[c.pid for c in children if c.poll() is None]);traceback.print_exc();raise

if __name__=='__main__':main()
