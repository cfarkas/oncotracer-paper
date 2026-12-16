"""Monitoring must not change fits, invent progress, or launch duplicate workers."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'blood_menet/scripts'))
import training_status as status
import training_console as console
import training_dashboard as dashboard
import incremental_progress as progress


class StatusTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.run=Path(self.tmp.name)
    def test_stopped_run_has_no_countdown_or_invented_elapsed(self):
        status.write(self.run/'provenance/policy_fine.json',dict(started_at=status.utc(),config={},recipes=status.RECIPES))
        with patch.object(status,'alive',return_value=False):data=status.snapshot(self.run)
        self.assertEqual(data['state'],'stopped')
        self.assertEqual(data['completed_fits'],0)
        self.assertIsNone(data['eta']['seconds']);self.assertIsNone(data['elapsed_seconds'])
        self.assertGreater(data['planned_eta']['low_seconds'],0)
    def test_completed_fits_reduce_active_eta(self):
        fits=[dict(name='fine_fold0_added_reference_inner',complete=False,history=[],target_epochs=20),
              dict(name='fine_fold0_added_reference_refit',complete=False,history=[],target_epochs=10)]
        config=dict(epochs=20,patience=8,steps_per_epoch=75,batch_size=64)
        with patch.object(status,'historical',return_value=dict(epochs_run=20,best_epoch=10,elapsed_seconds=200)):
            before=status.estimate(fits,config,{},True)
            fits[0]['complete']=True
            after=status.estimate(fits,config,{},True)
            self.assertLess(after['seconds'],before['seconds'])
            self.assertIsNone(status.estimate(fits,config,{},False)['seconds'])
            fits[1]['complete']=True
            self.assertEqual(status.estimate(fits,config,{},True)['confidence'],'finalizing')
    def test_current_epoch_speed_used(self):
        fit=dict(name='fine_fold0_added_reference_inner',complete=False,
                 history=[dict(epoch=5,elapsed_seconds=50)],target_epochs=20)
        with patch.object(status,'historical',return_value=dict(epochs_run=20,elapsed_seconds=400)):
            eta=status.estimate([fit],dict(epochs=20,patience=8),{},True)
        self.assertEqual(eta['seconds'],270)
        self.assertEqual(eta['fits_with_current_timing'],1)
    def test_pid_must_match_script_and_output(self):
        base=b'python\0/path/46_train_incremental_references.py\0'
        for args,expected in [(base+b'--output\0'+os.fsencode(self.run)+b'\0',True),
                              (base+b'--output='+os.fsencode(self.run)+b'\0',True),
                              (base+b'--output\0/wrong\0',False),(base,False),(b'python\0unrelated.py\0',False)]:
            with self.subTest(args=args),patch.object(Path,'read_bytes',return_value=args):
                self.assertEqual(status.alive(123,self.run),expected)
    def test_nan_epoch_is_json_safe(self):
        (self.run/'epochs.tsv').write_text('epoch\ttraining_loss\tvalidation_mean_TV\telapsed_seconds\n1\t0.1\tnan\t5\n2\tnan\t0.2\t10\n')
        rows=status.epoch_rows(self.run)
        self.assertEqual(len(rows),1);self.assertIsNone(rows[0]['validation_pp'])
        json.dumps(rows,allow_nan=False)
    def test_refit_shows_latest_inner_validation_curve(self):
        status.write(self.run/'launch.json',dict(worker_pid=123,started_at=status.utc(),configuration=dict(recipes=['added_reference'])))
        tag='fine_fold0_added_reference'
        status.write(self.run/'status_fine.json',dict(model=tag+'_refit',stage='training'))
        for phase,value in [('inner','.2'),('refit','')]:
            folder=self.run/'models'/(tag+'_'+phase);folder.mkdir(parents=True)
            (folder/'epochs.tsv').write_text('epoch\ttraining_loss\tvalidation_mean_TV\telapsed_seconds\n1\t0.1\t'+value+'\t5\n')
        with patch.object(status,'alive',return_value=True):data=status.snapshot(self.run)
        self.assertEqual(data['history_model'],tag+'_inner');self.assertEqual(data['history'][0]['validation_pp'],20)


class InstrumentationTests(unittest.TestCase):
    def exercise(self,fail):
        class Simulator:
            def draw(self,n):return object(),n
        original_draw=Simulator.draw;observed=[];returned=[]
        def fitter(ref,patient,part,stats,ids,validation,recipe,tag,seed,args,epochs):
            sim=Simulator()
            for _ in range(4):
                value=sim.draw(64);returned.append(value)
            if fail:raise RuntimeError('controlled fitting failure')
            return 'model',dict(epochs_run=2,best_epoch=1,elapsed_seconds=1)
        # Record the exact objects produced by the original draw, not approximate equality.
        def source(instance,n):
            value=original_draw(instance,n);observed.append(value);return value
        Simulator.draw=source
        api=SimpleNamespace(TRAINING=SimpleNamespace(CoverageRobustSimulator=Simulator))
        runner=SimpleNamespace(fit_model=fitter)
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp),epochs=2,steps_per_epoch=2,threads=1,device='cpu',log_every=1)
            progress.install(runner,api,args)
            with contextlib.redirect_stdout(io.StringIO()):
                if fail:
                    with self.assertRaisesRegex(RuntimeError,'controlled'):runner.fit_model(None,None,dict(ix=[1,2]),None,[1],None,'recipe','tag',1,args)
                else:self.assertEqual(runner.fit_model(None,None,dict(ix=[1,2]),None,[1],None,'recipe','tag',1,args)[0],'model')
            self.assertIs(Simulator.draw,source)
            self.assertEqual(len(observed),4)
            self.assertTrue(all(a is b for a,b in zip(observed,returned)))
            saved=status.load(Path(tmp)/'status_fine.json')
            self.assertEqual(saved['stage'],'fit_failed' if fail else 'evaluating_completed_fit')
    def test_original_draw_objects_and_fit_return_preserved(self):self.exercise(False)
    def test_original_draw_restored_on_fitting_error(self):self.exercise(True)


class ServiceTests(unittest.TestCase):
    def test_local_status_routes_and_host_checks(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(status,'snapshot',return_value=dict(app='fig4-training',state='stopped')):
            server=ThreadingHTTPServer(('127.0.0.1',0),dashboard.handler(Path(tmp)))
            worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
            url='http://127.0.0.1:'+str(server.server_port)
            try:
                with urllib.request.urlopen(url+'/api/status',timeout=2) as r:
                    self.assertEqual(json.load(r)['state'],'stopped');self.assertEqual(r.headers['Cache-Control'],'no-store')
                with self.assertRaises(urllib.error.HTTPError) as wrong:urllib.request.urlopen(url+'/etc/passwd',timeout=2)
                self.assertEqual(wrong.exception.code,404)
                with self.assertRaises(urllib.error.HTTPError) as external:urllib.request.urlopen(urllib.request.Request(url+'/api/status',headers={'Host':'external.test'}),timeout=2)
                self.assertEqual(external.exception.code,403)
                with self.assertRaises(urllib.error.HTTPError) as post:urllib.request.urlopen(urllib.request.Request(url+'/api/status',data=b'{}'),timeout=2)
                self.assertEqual(post.exception.code,501)
            finally:server.shutdown();server.server_close();worker.join(2)
    def test_console_captures_failure_and_does_not_import_real_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);worker=root/'blood_menet/scripts/46_train_incremental_references.py'
            worker.parent.mkdir(parents=True)
            worker.write_text("import sys\nprint('fixture stdout',flush=True)\nprint('fixture stderr',file=sys.stderr,flush=True)\nsys.exit(3)\n")
            output=root/'run';capture=io.StringIO()
            with patch.object(status,'ROOT',root),patch.object(status,'RUNS',root/'runs'),patch.object(sys,'argv',['monitor','--output',str(output),'--plain','--heartbeat','1']),contextlib.redirect_stdout(capture):
                code=console.main()
            self.assertEqual(code,3)
            self.assertEqual(status.load(output/'run_exit.json')['returncode'],3)
            self.assertEqual(status.load(output/'monitoring.json')['state'],'failed')
            log=(output/'logs/training.log').read_text()
            self.assertIn('fixture stdout',log);self.assertIn('fixture stderr',log)
            self.assertIn('Starting Python',capture.getvalue())
    def test_console_rejects_duplicate_supervisor_before_launch(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);lock=(root/'.console.lock').open('a')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                with patch.object(sys,'argv',['monitor','--output',str(root)]),patch.object(console.subprocess,'Popen') as launch:
                    with self.assertRaisesRegex(SystemExit,'active console'):console.main()
                    launch.assert_not_called()
            finally:lock.close()


if __name__=='__main__':unittest.main()
