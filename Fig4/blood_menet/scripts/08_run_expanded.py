#!/usr/bin/env python3
"""Reproduce the expanded reference preparation, training, and cell-type assessment."""
import argparse, fcntl, json, os, re, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
from expanded_common import *

def verified_training(run):
    receipt_path=run/"provenance/training.json"
    receipt=json.loads(receipt_path.read_text())
    if receipt.get("status")!="complete" or len(receipt["models"])!=12:
        raise ValueError("All twelve models and their assessment must be complete")
    for item in [receipt["script"],receipt["source_preparation"],*receipt["models"],*receipt["source_data"]]:
        if stamp(item["path"])!=item:
            raise ValueError("Completed training artifact changed: "+item["path"])
    for item in receipt["models"]:
        model=json.loads(Path(item["path"]).read_text())
        if model.get("status")!="complete" or stamp(model["weights"]["path"])!=model["weights"]:
            raise ValueError("Completed model checksum changed")
        with np.load(Path(item["path"]).with_name("features.npz"),allow_pickle=False) as feature:
            if feature["indices"].tolist()!=model["inputs"]["features"] or feature["classes"].tolist()!=model["classes"]:
                raise ValueError("Completed model feature or class identity changed")
    inputs=json.loads((run/"inputs.json").read_text())
    for key in ("architecture","training_script","preparation"):
        if stamp(inputs[key]["path"])!=inputs[key]:
            raise ValueError("Completed training input changed: "+key)
    decision_path=run/"publication_decision.json"
    decision=json.loads(decision_path.read_text())
    if decision.get("status")!="completed":
        raise ValueError("Training assessment has no completed decision")
    return dict(training=stamp(receipt_path),decision=stamp(decision_path),inputs=stamp(run/"inputs.json"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--max-steps",type=int,default=5000)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--run-name",default="menet_v1")
    p.add_argument("--skip-preparation",action="store_true",help="Reuse checksum-verified prepared references")
    p.add_argument("--skip-single-cell-preparation",action="store_true",help="Require a completed external PBMC cache")
    p.add_argument("--without-single-cell-check",action="store_true",help="Run supervised reference benchmark only")
    p.add_argument("--finish-single-cell-check",action="store_true",
        help="Resume only the external projection after verifying completed training and assessment")
    a=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",a.run_name):p.error("Invalid run name")
    if a.finish_single_cell_check and a.without_single_cell_check:p.error("Conflicting single-cell options")
    if a.workers<1 or a.threads<1 or a.max_steps<200 or a.batch_size<2:p.error("Invalid resource/training setting")
    BASE.mkdir(parents=True,exist_ok=True)
    lock=(BASE/".training.lock").open("a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit("An expanded training pipeline is already running.")
    commands=[]
    scriptdir=Path(__file__).parent
    def execute(name,args):
        command=[sys.executable,"-u",str(scriptdir/name),*args]
        commands.append(command)
        print("Running",name,flush=True)
        subprocess.run(command,check=True)
    launch=dict(started_at=now(),pid=os.getpid(),configuration=vars(a),python=sys.executable,
        script=stamp(__file__),GPU_memory_fraction_cap=.33,CPU_threads=a.threads,preparation_workers=a.workers,
        main_figure_automatically_changed=False)
    write_json(BASE/"training_launch.json",launch)
    write_json(BASE/"training_queue.json",dict(pid=os.getpid(),started_at=launch["started_at"],
        phase="resuming_external_check" if a.finish_single_cell_check else "running_pipeline",
        last_checked_at=now()))
    single_cell_process = None
    single_cell_pid = None
    single_cell_start = None
    single_cell_log = None
    def process_start(pid):
        try:
            fields=(Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()
            return None if fields[0]=="Z" else fields[19]
        except (OSError,IndexError):
            return None
    try:
        preparation_receipt=BASE/"provenance/preparation.json"
        resumed_training=None
        if a.finish_single_cell_check:
            resumed_training=verified_training(BASE/"runs"/a.run_name)
            if not (BASE/"provenance/external_pbmc_preparation.json").exists():
                raise ValueError("Completed external PBMC preparation is required")
            print("Verified completed models and assessment; resuming only external projection",flush=True)
        elif not a.skip_preparation:
            if preparation_receipt.exists():
                prepared=json.loads(preparation_receipt.read_text())
                for item in prepared["inputs"]+prepared["outputs"]+prepared["scripts"]:
                    if sha(item["path"])!=item["sha256"]:
                        raise ValueError("Prepared reference inputs/code changed; use a new audited experiment version")
                print("Verified completed expanded reference preparation",flush=True)
            else:
                execute("05_prepare_expanded.py",["--workers",str(a.workers)])
        elif not preparation_receipt.exists():
            raise ValueError("--skip-preparation needs completed prepared inputs")
        if not a.without_single_cell_check and not (BASE/"provenance/external_pbmc_preparation.json").exists():
            if a.skip_single_cell_preparation:
                raise ValueError("External PBMC preparation is not complete")
            external_launch = BASE/"provenance/external_pbmc_preparation_launch.json"
            previous=json.loads(external_launch.read_text()) if external_launch.exists() else {}
            if previous and process_start(previous["pid"])==previous.get("process_start"):
                single_cell_pid=previous["pid"]
                single_cell_start=previous["process_start"]
                print("Reusing active external PBMC preparation",single_cell_pid,flush=True)
            else:
                command=[sys.executable,"-u",str(scriptdir/"07_project_single_cells.py"),"--prepare-only","--workers",str(a.workers)]
                commands.append(command)
                single_cell_log=(BASE/"logs/single_cell_preparation.log").open("a")
                single_cell_process=subprocess.Popen(command,stdout=single_cell_log,stderr=subprocess.STDOUT)
                single_cell_pid=single_cell_process.pid
                single_cell_start=process_start(single_cell_pid)
                write_json(external_launch,dict(pid=single_cell_pid,process_start=single_cell_start,command=command,started_at=now()))
        if not a.finish_single_cell_check:
            execute("06_train_expanded.py",["--device",a.device,"--max-steps",str(a.max_steps),
                "--batch-size",str(a.batch_size),"--threads",str(a.threads),"--run-name",a.run_name])
        if not a.without_single_cell_check:
            while single_cell_pid and process_start(single_cell_pid)==single_cell_start:
                update_status("waiting_for_external_single_cell_preparation",run=str(BASE/"runs"/a.run_name),pid=single_cell_pid)
                time.sleep(10)
            if single_cell_process is not None and single_cell_process.wait()!=0:
                raise RuntimeError("External PBMC preparation failed; see its log")
            if not (BASE/"provenance/external_pbmc_preparation.json").exists():
                raise RuntimeError("External PBMC preparation did not complete")
            update_status("external_single_cell_projection",run=str(BASE/"runs"/a.run_name),figure4_changed=False)
            execute("07_project_single_cells.py",["--project-only","--workers",str(a.workers),"--device",a.device,"--run-name",a.run_name])
        decision=json.loads((BASE/"runs"/a.run_name/"publication_decision.json").read_text())
        write_json(BASE/"pipeline_completion.json",dict(status="complete",completed_at=now(),commands=commands,
            launch=launch,publication_decision=decision,resumed_training=resumed_training,
            external_single_cell_check=not a.without_single_cell_check))
        failure=BASE/"pipeline_failure.json"
        if failure.exists():
            history=BASE/"provenance/pipeline_failures"
            history.mkdir(parents=True,exist_ok=True)
            failure.rename(history/(launch["started_at"].replace(":","-")+".json"))
        update_status("pipeline_complete",status="completed",run=str(BASE/"runs"/a.run_name),figure4_changed=False,
                      acceptance=decision["task_acceptance"])
        write_json(BASE/"training_queue.json",dict(pid=os.getpid(),started_at=launch["started_at"],
            phase="completed",completed_at=now(),last_checked_at=now(),
            task_acceptance=decision["task_acceptance"],figure4_changed=False))
    except Exception as error:
        write_json(BASE/"pipeline_failure.json",dict(failed_at=now(),error=str(error),traceback=traceback.format_exc(),commands=commands))
        update_status("pipeline_failed",error=str(error))
        write_json(BASE/"training_queue.json",dict(pid=os.getpid(),phase="failed",last_checked_at=now(),error=str(error)))
        raise
    finally:
        if single_cell_log is not None:single_cell_log.close()
        lock.close()

if __name__=="__main__":main()
