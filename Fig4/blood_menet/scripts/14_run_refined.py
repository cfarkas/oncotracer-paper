#!/usr/bin/env python3
"""Reproduce the five sparse-data refinements and the native CelFiE-ISH comparison."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from refined_common import *
SCRIPTS=Path(__file__).resolve().parent

def process_identity(pid,expected):
 try:
  path=Path("/proc")/str(pid)
  command=(path/"cmdline").read_bytes().replace(b"\0",b" ").decode()
  fields=(path/"stat").read_text().rsplit(")",1)[1].split()
  if fields[0]=="Z":return None
  if expected not in command:raise ValueError("PID does not belong to "+expected)
  return fields[19]
 except FileNotFoundError:return None

def await_owned(pid,expected):
 identity=process_identity(pid,expected)
 while identity is not None and process_identity(pid,expected)==identity:time.sleep(5)

def verify_preparation(name):
 r=json.loads((BASE/"provenance"/name).read_text())
 verify(r["script"])
 for item in r["outputs"]:verify(item)
 if "common" in r:verify(r["common"])
 if "policy" in r:verify(r["policy"])
 if name=="patient_reads.json" and not (r.get("interior_native_count_parity") and r.get("boundary_harmonized_feature_parity")):raise ValueError("Audited interior native input parity is required")
 return stamp(BASE/"provenance"/name)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--workers",type=int,default=4);p.add_argument("--read-workers",type=int,default=2)
 p.add_argument("--threads",type=int,default=4);p.add_argument("--device",default="cuda:0")
 p.add_argument("--max-steps",type=int,default=15000);p.add_argument("--batch-size",type=int,default=128)
 p.add_argument("--mixtures",type=int,default=48)
 p.add_argument("--destination",type=Path,default=BASE/"raw_data")
 p.add_argument("--skip-preparation",action="store_true",help="Require completed checksum-verified reference and native-read preparations")
 p.add_argument("--await-reference-pid",type=int);p.add_argument("--await-read-pid",type=int)
 a=p.parse_args()
 if min(a.workers,a.read_workers,a.threads,a.batch_size,a.mixtures)<1 or a.max_steps<250:p.error("Invalid resource or training settings")
 BASE.mkdir(parents=True,exist_ok=True);(BASE/"logs").mkdir(exist_ok=True)
 lock=(BASE/".pipeline.lock").open("a+")
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit("The refined pipeline is already running")
 launch=dict(started_at=now(),pid=os.getpid(),script=stamp(__file__),
  configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
  python=sys.executable,main_figure_automatically_changed=False,GPU_memory_fraction=.33)
 write_json(BASE/"training_launch.json",launch)
 commands=[];running=[]
 def start(name,options,log):
  command=[sys.executable,"-u",str(SCRIPTS/name),*options];commands.append(command)
  handle=(BASE/"logs"/log).open("a")
  child=subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT);handle.close();running.append(child)
  print("Started",name,"PID",child.pid,"log",log,flush=True)
  write_json(BASE/"pipeline_processes.json",dict(updated_at=now(),runner_pid=os.getpid(),children=[r.pid for r in running if r.poll() is None],commands=commands))
  return child
 def execute(name,options,log):
  child=start(name,options,log);code=child.wait()
  if code:raise RuntimeError(name+" failed with exit "+str(code)+"; see logs/"+log)
 try:
  status("verifying_resources",runner_pid=os.getpid())
  execute("09_gather_refined_resources.py",["--destination",str(a.destination)],"extra_resources.log")
  if a.await_reference_pid:
   status("waiting_for_reference_preparation",pid=a.await_reference_pid)
   await_owned(a.await_reference_pid,"09_prepare_refined_references.py")
  if not a.skip_preparation and not a.await_reference_pid:
   execute("09_prepare_refined_references.py",["--workers",str(a.workers)],"reference_preparation.log")
  verify_preparation("references.json")
  if a.await_read_pid:
   status("waiting_for_native_read_preparation",pid=a.await_read_pid)
   await_owned(a.await_read_pid,"10_prepare_refined_reads.py")
   execute("10b_complete_refined_reads.py",["--assemble-only"],"native_assembly.log")
  if not a.skip_preparation and not a.await_read_pid:
   execute("10b_complete_refined_reads.py",["--workers",str(a.read_workers)],"native_reads.log")
  verified=[verify_preparation("references.json"),verify_preparation("patient_reads.json")]
  celfie=start("12_assess_celfie_ish.py",["--workers",str(a.read_workers)],"celfie_ish.log")
  neural=start("11_train_refined_models.py",["--device",a.device,"--threads",str(a.threads),
   "--max-steps",str(a.max_steps),"--batch-size",str(a.batch_size),"--mixtures",str(a.mixtures)],"model_training.log")
  status("training_and_celfie_assessment",runner_pid=os.getpid(),model_pid=neural.pid,celfie_pid=celfie.pid)
  while neural.poll() is None or celfie.poll() is None:
   if any(r.poll() not in [None,0] for r in [neural,celfie]):
    raise RuntimeError("A benchmark child failed; see model_training.log and celfie_ish.log")
   time.sleep(5)
  execute("13_summarize_refined_models.py",[],"assessment_report.log")
  with (BASE/"logs"/"scientific_tests.log").open("w") as handle:
   subprocess.run([sys.executable,"-m","unittest","discover","-s",str(ROOT/"tests")],stdout=handle,stderr=subprocess.STDOUT,check=True)
  shutil.copy2(BASE/"logs/scientific_tests.log",ROOT/"logs/scientific_tests.log")
  with (BASE/"logs"/"figure4_validation.log").open("w") as handle:
   subprocess.run([sys.executable,str(ROOT/"scripts/07_validate.py")],stdout=handle,stderr=subprocess.STDOUT,check=True)
  write_json(BASE/"provenance/pipeline.json",dict(status="complete",completed_at=now(),launch=launch,preparation=verified,
   commands=commands,model_assessment=stamp(BASE/"provenance/model_assessment.json"),
   celfie_assessment=stamp(BASE/"provenance/celfie_assessment.json"),decision=stamp(BASE/"publication_decision.json"),figure4_changed=False))
  status("complete",figure4_changed=False,report=str(BASE/"assessment_summary.txt"))
 except BaseException as error:
  status("failed",error=repr(error),children_still_running=[r.pid for r in running if r.poll() is None],logs=str(BASE/"logs"))
  traceback.print_exc();raise
if __name__=="__main__":main()
