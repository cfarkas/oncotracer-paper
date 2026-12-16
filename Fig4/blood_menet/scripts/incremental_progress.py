"""Instrumentation around the existing fitter; no training arithmetic changes."""
import functools
import json
import os
import time
from refined_common import now, write_json


def install(runner,api,args):
    original_fit=runner.fit_model
    context={}
    def update(namespace,stage,**values):
        context.update(values)
        write_json(namespace.output/'status_fine.json',dict(updated_at=now(),pid=os.getpid(),stage=stage,task='fine',**context))
    runner.update=update
    @functools.wraps(original_fit)
    def traced(ref,patient,part,stats,ids,validation,recipe,tag,seed,namespace,epochs=None):
        context.clear();target=epochs or namespace.epochs;count=0;started=time.monotonic()
        update(namespace,'fitting',model=tag,recipe=recipe,epoch=0,max_epochs=target,step=0,
               steps_per_epoch=namespace.steps_per_epoch,profiles=len(ids),regions=len(part['ix']),
               CPU_threads=namespace.threads,device=namespace.device,fit_started_at=now())
        print(f'[fit] START {tag} | {len(ids)} profiles | {len(part["ix"]):,} regions | up to {target} epochs | {namespace.steps_per_epoch} batches/epoch',flush=True)
        simulator=api.TRAINING.CoverageRobustSimulator;original_draw=simulator.draw
        def draw(instance,*draw_args,**draw_kw):
            nonlocal count
            result=original_draw(instance,*draw_args,**draw_kw);count+=1
            epoch=(count-1)//namespace.steps_per_epoch+1;step=(count-1)%namespace.steps_per_epoch+1
            if step==1 or step%namespace.log_every==0 or step==namespace.steps_per_epoch:
                update(namespace,'fitting',epoch=epoch,step=step,fit_elapsed_seconds=time.monotonic()-started)
                print(f'[batch] {tag} | epoch {epoch}/{target} | batch {step}/{namespace.steps_per_epoch} | elapsed {time.monotonic()-started:.1f}s',flush=True)
            return result
        simulator.draw=draw
        try:
            result=original_fit(ref,patient,part,stats,ids,validation,recipe,tag,seed,namespace,epochs)
            receipt=result[1]
            print(f'[fit] DONE {tag} | epochs {receipt["epochs_run"]} | selected epoch {receipt["best_epoch"]} | {receipt["elapsed_seconds"]:.1f}s',flush=True)
            update(namespace,'evaluating_completed_fit',epoch=receipt['epochs_run'],step=namespace.steps_per_epoch)
            return result
        except BaseException as error:
            update(namespace,'fit_failed',error=type(error).__name__+': '+str(error))
            raise
        finally:simulator.draw=original_draw
    runner.fit_model=traced
    return update
