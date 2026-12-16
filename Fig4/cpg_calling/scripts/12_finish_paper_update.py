#!/usr/bin/env python3
"""Finish the authorized paper update after complete calling/reference evidence.

--wait is an optional coordinator for already-running work. It does not launch
missing recalls, substitute partial results, or skip failed prerequisite stages.
The canonical from-inputs workflow remains Fig4/make_figure4.sh --full.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE=Path(__file__).resolve().parents[1]
FIG4=BASE.parent
PAPER=FIG4.parent
ENV=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
STATE=FIG4/'provenance/calling_update_execution.json'


def load(path):return json.loads(Path(path).read_text())


def record(status,phase,**extra):
    value=dict(status=status,phase=phase,pid=os.getpid(),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra)
    temp=STATE.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(STATE)


def ready():
    pending=[];plan=load(BASE/'inputs/full_candidate_plan.json');label=plan['caller_label']
    for sid in plan['samples']:
        for role,path in [('recall',BASE/'full'/label/sid/'completed.json'),
                          ('classification',BASE/'classifiers'/label/sid/'classification.json'),
                          ('projection',BASE/'projections'/label/'samples'/sid/'completed.json')]:
            if not path.is_file():pending.append(sid+': '+role)
    for role,path,fields in [
        ('full candidate validation',BASE/'source_data/full_candidate_validation.json',{'status':'passed'}),
        ('complete source overlay',BASE/'publication_overlay'/label/'manifest.json',{'status':'complete_candidate_not_promoted'}),
        ('source overlay validation',BASE/'publication_overlay_checks/validation.json',{'status':'passed'}),
        ('original reference comparison',FIG4/'reference_refinement/validation.json',{'status':'passed','results_required':True,'domain':'all'})]:
        if not path.is_file() or any(load(path).get(k)!=v for k,v in fields.items()):pending.append(role)
    return pending


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--calling-receipt',type=Path,help='Optional external coordinator receipt; a failed state stops this coordinator')
    args=parser.parse_args();last=None
    try:
        while True:
            if args.calling_receipt and args.calling_receipt.exists():
                result=load(args.calling_receipt)
                if result['status']=='failed':raise RuntimeError('Whole-calling coordinator failed; inspect '+str(args.calling_receipt))
            pending=ready()
            if not pending:break
            if pending!=last:
                record('waiting','prerequisites',pending=pending)
                print('Waiting:',', '.join(pending),flush=True);last=pending
            if not args.wait:raise RuntimeError('Required complete evidence is unavailable')
            time.sleep(30)
        steps=[('original_reference_report',[sys.executable,str(FIG4/'reference_refinement/run_all.py'),'--report']),
               ('selected_callset_assessment_and_matched_refinement',['bash',str(FIG4/'05_select_calling_update.sh')]),
               ('render_figures_1_4_S3',['bash',str(FIG4/'06_make_figure4.sh')]),
               ('validate_paper_update',['bash',str(FIG4/'07_validate_figure4.sh')])]
        for phase,command in steps:
            record('running',phase,command=command)
            print('Running:',phase,flush=True)
            subprocess.run(command,cwd=PAPER,env=ENV,check=True)
        final=load(FIG4/'provenance/paper_methylation_update.json')
        if final['status']!='complete':raise ValueError('Final figure update receipt is incomplete')
        record('complete','validated_paper_update',result=str(FIG4/'provenance/paper_methylation_update.json'),
               selected_callset=final['methylation_callset']['caller_label'])
        print('Paper methylation update completed and validated',flush=True)
    except Exception as exc:
        record('failed','requires_inspection',error=repr(exc))
        raise


if __name__=='__main__':main()
