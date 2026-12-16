"""Integration and leakage checks for the opt-in MEnet-inspired retraining path."""
import argparse, copy, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'blood_menet/scripts'))
import numpy as np
import torch
import menet_model_experiment as experiment
import menet_reference_import as importer
import menet_download_training as launch
from refined_common import FINE_PARENT,stamp,write_json

torch.set_num_threads(2)


def fixture():
    rng=np.random.default_rng(11);classes=['Memory B cell','NK cell','Naive B cell'];rows=[];beta=[]
    for fold in range(3):
        for donor in range(3):
            for k,label in enumerate(classes):
                rows.append(dict(id=f'fold{fold}:donor{donor}:{k}',study=f'study{fold}',group=f'study{fold}:donor{donor}',
                                 fine=label,broad=FINE_PARENT[label],fold=fold,role='train',kind='synthetic_test_only'))
                pattern=np.full(180,.1);pattern[k*60:(k+1)*60]=.9
                beta.append(np.clip(pattern+rng.normal(0,.01,180),0,1))
    for k,label in enumerate(classes):
        rows.append(dict(id=f'reserved{k}',study='study0',group='study0:reserved',fine=label,broad=FINE_PARENT[label],fold=-1,role='unseen_donor_check',kind='synthetic_test_only'))
        beta.append(beta[k].copy())
    ref={k:np.array([r[k] for r in rows]) for k in rows[0]}
    ref.update(beta=np.array(beta,dtype=np.float32),observations=np.full((len(rows),180),10,np.float32),features=np.array([f'chr1:{i*1000}' for i in range(180)]))
    patient=dict(samples=np.array(['synthetic_high','synthetic_sparse']),sites=np.full((2,180),4,np.float32),X=np.full((2,180),.5,np.float32))
    patient['sites'][1,::6]=0
    return ref,patient,classes


class ReferenceAndPartitionTests(unittest.TestCase):
    def test_replication_is_not_independent_CpG_evidence(self):
        rows=[dict(donor='a'),dict(donor='a'),dict(donor='b')]
        donors,beta,n=importer.collapse_donor_probes(np.array([[.1,.3,np.nan],[.3,.5,np.nan],[.6,np.nan,.8]]),rows,np.array([0,0,1]),2)
        self.assertEqual(donors,['a','b']);np.testing.assert_equal(n,[[2,0],[1,1]])
        self.assertAlmostEqual(float(beta[0,0]),.3,places=6);self.assertTrue(np.isnan(beta[0,1]))

    def test_verified_7zip_source_is_read_without_touching_collection(self):
        import shutil,sqlite3,subprocess
        exe=shutil.which('7zz') or shutil.which('7z') or shutil.which('7za')
        if not exe:self.skipTest('7-Zip unavailable')
        with tempfile.TemporaryDirectory(prefix='fig4-archive-test-') as tmp:
            folder=Path(tmp);raw=folder/'matrix.csv';raw.write_text('probe,donor\nCG1,0.5\n')
            original=stamp(raw);archive=folder/'matrix.csv.7z'
            subprocess.run([exe,'a','-mmt=2',str(archive),raw.name],cwd=folder,stdout=subprocess.DEVNULL,check=True)
            packed=stamp(archive)
            with sqlite3.connect(folder/'collection.sqlite') as db:
                db.execute('CREATE TABLE archives(url,source_sha256,source_bytes,archive_path,archive_bytes,archive_sha256,member,state)')
                db.execute('INSERT INTO archives VALUES(?,?,?,?,?,?,?,?)',('test-url',original['sha256'],original['bytes'],str(archive),packed['bytes'],packed['sha256'],raw.name,'verified'))
            raw.unlink();source=dict(path=str(raw),sha256=original['sha256'],collection='test',url='test-url')
            with patch.dict(importer.registry.COLLECTIONS,{'test':folder}):
                restored=importer.resolve_payload(source,folder/'prepared')
                self.assertEqual(stamp(restored)['sha256'],original['sha256']);self.assertFalse(raw.exists())
                self.assertEqual(importer.resolve_payload(source,folder/'prepared'),restored)
                archive.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'Changed input'):importer.resolve_payload(source,folder/'prepared')

    def test_unlabelled_or_malignant_donor_refused(self):
        record=dict(title=['Sorted CD8 CXCR3- TCM from AML donor R50108'],organism_ch1=['Homo sapiens'])
        with self.assertRaisesRegex(ValueError,'Unrecognized'):importer.memory_cd8_samples({'GSM':record},['','array'])

    def test_actual_metadata_groups_repeated_arrays(self):
        _,samples=importer.geo(importer.metadata_path('GSE311289'))
        arrays=[x for r in samples.values() for x in r.get('description',[]) if '_R' in x and 'C' in x]
        rows=importer.memory_cd8_samples(samples,['']+arrays)
        self.assertEqual(len(rows),20);self.assertEqual(len(set(r['donor'] for r in rows)),9)

    def test_no_donor_or_reserved_reference_leaks(self):
        ref,_,_=fixture()
        for fold in range(3):
            outer,train,inner,test=experiment.fold_groups(ref,fold,17+fold)
            self.assertFalse(set(ref['group'][train])&set(ref['group'][inner]))
            self.assertFalse(set(ref['group'][outer])&set(ref['group'][test]))
            self.assertTrue((ref['role'][outer]=='train').all())

    def test_missingness_does_not_reveal_nonzero_labels(self):
        ref,patient,classes=fixture();ref['beta'][ref['fine']=='NK cell',:20]=np.nan
        f=dict(ix=np.arange(180),imputation=np.full(180,.5,np.float32))
        def draw_for(k):
            def weights(rng,n,available,K):
                value=np.zeros((n,K),np.float32);value[:,k]=1;return value
            with patch.object(experiment.API,'mixture_weights',weights):
                sim=experiment.SparseSimulator(ref,patient,ref['fine'],classes,np.flatnonzero(ref['role']=='train'),f,15,'cpu',False)
                return sim.draw(8,1)
        x,y,n=draw_for(0);xx,yy,nn=draw_for(1)
        np.testing.assert_equal(n.numpy(),nn.numpy());self.assertTrue((n[:,:20]==0).all())
        self.assertTrue((n[:,::6]==0).all());self.assertFalse(np.array_equal(y,yy))

    def test_failures_are_counted_and_confusion_is_for_pure_cases(self):
        experiment.evaluate_predictions.classes=['Memory B cell','NK cell']
        rows=[];cells=[];conf=[];n=np.full((3,80),2.);n[0]=0
        experiment.evaluate_predictions(rows,cells,conf,'test',0,np.array([[.9,.1],[.2,.8],[.5,.5]]),
            np.array([[1,0],[0,1],[.5,.5]]),n,['a','b','c'],np.array([True,True]))
        self.assertEqual(rows[0]['total_variation'],1);self.assertFalse(rows[0]['evaluable'])
        self.assertEqual(len(conf),2);self.assertEqual(conf[0]['prediction'],'Unresolved')

    def test_gpu_with_sequencing_is_refused(self):
        def runner(cmd,**kw):
            return argparse.Namespace(stdout='GPU-example, 22000' if '--id=0' in cmd else 'GPU-example, 123, dorado_basecall_server, 20000')
        with self.assertRaisesRegex(ValueError,'occupied'):launch.gpu_check('cuda:0',runner)
        self.assertIsNone(launch.gpu_check('cpu',runner))

    def test_resume_cannot_change_scientific_settings(self):
        a=launch.parser().parse_args([]);config=launch.science_config(a)
        b=launch.parser().parse_args(['--epochs','90'])
        with self.assertRaisesRegex(ValueError,'settings changed'):launch.science_config(b,config)


class EndToEndTests(unittest.TestCase):
    def test_train_evaluate_report_and_resume_cpu(self):
        ref,patient,classes=fixture()
        with tempfile.TemporaryDirectory(prefix='fig4-menet-integration-') as tmp:
            output=Path(tmp)/'run';incumbent=Path(tmp)/'synthetic_incumbent'
            for d in ['models','provenance','source_data','cache','figures']:(output/d).mkdir(parents=True)
            for fold in range(3):
                folder=incumbent/'models'/f'fine_coverage_flat_fold{fold}_seed{20261122+fold}';folder.mkdir(parents=True)
                groups=np.flatnonzero((ref['role']=='train')&(ref['fold']!=fold))
                A=experiment.API.node_means(ref,ref['fine'],classes,groups)
                np.savez_compressed(folder/'features.npz',ix=np.arange(180),A=A,imputation=A.mean(1),supported=np.ones(3,bool),classes=np.array(classes))
                torch.manual_seed(fold);model=experiment.API.CompositionNet(180,classes,'coverage_flat');torch.save(model.state_dict(),folder/'weights.pt')
                write_json(folder/'training.json',dict(inputs=dict(method='coverage_flat',train_groups=ref['group'][groups].tolist(),validation_groups=[]),weights=stamp(folder/'weights.pt'),feature_file=stamp(folder/'features.npz')))
            args=argparse.Namespace(output=output,identity='synthetic-integration-fixture',epochs=2,minimum_epochs=1,patience=2,steps_per_epoch=2,
                batch_size=8,max_features=180,mixtures=8,validation_mixtures=8,final_seeds=1,seed=73,strategies=experiment.STRATEGIES,
                threads=2,device='cpu',log_every=10)
            result=experiment.run(args,ref,patient,incumbent)
            self.assertIn(result['selected_strategy'],args.strategies)
            self.assertTrue((output/'figures/Training_comparison.pdf').stat().st_size>10000)
            self.assertTrue((output/'source_data/training_epochs.csv').exists())
            import pandas as pd
            projections=pd.read_csv(output/'source_data/patient_projections.tsv',sep='\t')
            self.assertTrue('supported_in_reference_benchmark' in projections)
            self.assertFalse(projections.clinical_fraction_validated.any())
            histories={str(p):stamp(p)['sha256'] for p in (output/'models').glob('*/epochs.tsv')}
            repeated=experiment.run(args,ref,patient,incumbent)
            self.assertEqual(result,repeated)
            self.assertEqual(histories,{str(p):stamp(p)['sha256'] for p in (output/'models').glob('*/epochs.tsv')})
            args.identity='changed-fixture'
            with self.assertRaisesRegex(ValueError,'Changed completed fit'):experiment.run(args,ref,patient,incumbent)


if __name__=='__main__':unittest.main()
