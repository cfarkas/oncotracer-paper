"""Meaningful CPU integration, held-out leakage and publication rollback checks."""
import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'blood_menet/scripts'))
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
import torch
import autoencoder_nnls_experiment as ae
import autoencoder_nnls_training as launch
import autoencoder_nnls_publication as publication
from refined_common import stamp,write_json,write_tsv,load_npz
from test_menet_retraining import fixture

torch.set_num_threads(2)


def write_test_config(output,settings):
    dummy=output/'input_receipt.json';write_json(dummy,{'test':'synthetic references, not clinical results'})
    write_json(output/'provenance/run_configuration.json',dict(kind=ae.KIND,identity='test-only',settings=settings,
        sources=[],inputs=[],incumbents=[],reference_snapshot=stamp(dummy)))


def synthetic_benchmark():
    rows=[];cells=[];patients=[]
    classes=['Memory B cell','NK cell']
    for fold in range(3):
        for case in range(24):
            truth=np.array([1.,0.]) if case%2 else np.array([0.,1.])
            for method,error in zip(ae.METHODS,[.02,.12,.2]):
                pred=truth*(1-error)+(1-truth)*error
                key=dict(method=method,fold=fold,case=case,coverage_sample='test')
                rows.append(dict(**key,evaluable=True,total_variation=error))
                for k,c in enumerate(classes):cells.append(dict(**key,cell_type=c,true_fraction=truth[k],predicted_fraction=pred[k],evaluable=True))
    for sample in ['s1','s2']:
        for c in classes:patients.append(dict(sample=sample,cell_type=c,fraction=.5,assessable=True))
    return pd.DataFrame(rows),pd.DataFrame(cells),pd.DataFrame(patients)


class ScientificTests(unittest.TestCase):
    def test_cli_threshold_aliases_and_frozen_settings(self):
        args=launch.parser().parse_args(['--error','20','--false_positive','7'])
        settings=launch.settings(args)
        self.assertEqual(settings['error'],20);self.assertEqual(settings['false_positive'],7)
        changed=launch.parser().parse_args(['--error','10'])
        with self.assertRaisesRegex(ValueError,'NEW'):launch.settings(changed,settings)
        with self.assertRaisesRegex(ValueError,'between'):launch.settings(launch.parser().parse_args(['--false-positive','101']))
        zero=launch.settings(launch.parser().parse_args(['--error','0','--false_positive','0']))
        self.assertEqual(zero['error'],0)

    def test_gates_receive_gradients_and_missing_placeholders_do_not_matter(self):
        torch.manual_seed(3);model=ae.FeatureAutoencoder(100,3,16,8)
        x=torch.rand(8,100);n=torch.full_like(x,4);n[:,:10]=0
        y=torch.softmax(torch.randn(8,3),1);target=torch.rand(8,100)
        loss,*_=ae.loss_terms(model,x,y,n,target,n,.5,.02);loss.backward()
        self.assertTrue(torch.isfinite(model.log_alpha.grad).all());self.assertGreater(float(model.log_alpha.grad.abs().sum()),0)
        model.eval();x2=x.clone();x2[:,:10]=1000
        with torch.no_grad():
            p=model(x,n)[0];q=model(x2,n)[0]
        np.testing.assert_allclose(p,q,atol=0,rtol=0)
        self.assertTrue(((model.gate_probability()>0)&(model.gate_probability()<1)).all())

    def test_denoising_never_creates_observed_evidence(self):
        ref,patient,classes=fixture();ref['beta'][ref['fine']=='NK cell',:20]=np.nan
        f=dict(ix=np.arange(180),imputation=np.full(180,.5,np.float32))
        groups=np.flatnonzero(ref['role']=='train')
        def draw(k):
            def weights(rng,n,available,K):
                y=np.zeros((n,K),np.float32);y[:,k]=1;return y
            with patch.object(ae.previous.API,'mixture_weights',weights):
                sim=ae.DenoisingSimulator(ref,patient,ref['fine'],classes,groups,f,19,'cpu',True)
                return sim.draw(10,1)
        x,y,n,target,original=draw(0);xx,yy,nn,tt,oo=draw(1)
        np.testing.assert_equal(n.numpy(),nn.numpy());np.testing.assert_equal(original.numpy(),oo.numpy())
        self.assertTrue((n<=original).all());self.assertTrue((n[:,:20]==0).all());self.assertTrue((original[:,::6]==0).all())
        model=ae.FeatureAutoencoder(180,3,16,8).eval()
        altered=target.clone();altered[original==0]=200
        a=ae.loss_terms(model,x,y,n,target,original,.5,.02)[0]
        b=ae.loss_terms(model,x,y,n,altered,original,.5,.02)[0]
        self.assertAlmostEqual(float(a.detach()),float(b.detach()),places=6)

    def test_selected_nnls_fits_measured_values_only(self):
        rng=np.random.default_rng(7);A=rng.uniform(.05,.95,(150,3)).astype(np.float32);truth=np.array([[.2,.3,.5]])
        f=dict(ix=np.arange(150),A=A,imputation=A.mean(1),supported=np.ones(3,bool))
        data=dict(feature_ix=np.arange(150),x=truth@A.T,n=np.full((1,150),4.),y=truth)
        selected=ae.subset_features(f,np.arange(100))
        pred,n,good,err=ae.measured_nnls(selected,data,['a','b','c'])
        np.testing.assert_allclose(pred,truth,atol=1e-5);self.assertTrue(good[0])
        changed=copy.deepcopy(data);changed['x'][:,100:]=99
        np.testing.assert_allclose(ae.measured_nnls(selected,changed,['a','b','c'])[0],pred,atol=0)
        changed['n'][:,:80]=0
        self.assertFalse(ae.measured_nnls(selected,changed,['a','b','c'])[2][0])

    def test_no_leakage_and_incumbent_test_overlap_refused(self):
        ref,patient,classes=fixture()
        for fold in range(3):
            outer,train,inner,test=ae.previous.fold_groups(ref,fold,11)
            self.assertFalse(set(ref['group'][train])&set(ref['group'][inner]))
            self.assertFalse(set(ref['group'][outer])&set(ref['group'][test]))
            self.assertFalse(np.isin(ref['role'][outer],['unseen_donor_check','leukemia_challenge']).any())
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);f=folder/'models/fold0';f.mkdir(parents=True)
            np.savez_compressed(f/'selected_features.npz',classes=np.array(classes))
            write_json(folder/'provenance/fold0.json',dict(fitting_groups=[str(ref['group'][test[0]])],inner_groups=[]))
            with self.assertRaisesRegex(ValueError,'held-out'):ae.load_incumbent(folder,0,classes,ref,test)

    def test_win_requires_error_fpr_coverage_and_paired_truth(self):
        rows,cells,patients=synthetic_benchmark();decision,support=ae.paired_decision(rows,cells,patients)
        self.assertTrue(decision['eligible']);self.assertTrue(all(r['supported_in_reference_benchmark'] for r in support if r['method']==ae.METHODS[0]))
        _,strict=ae.paired_decision(rows,cells,patients,error_limit=1,false_positive_limit=10)
        self.assertFalse(any(r['supported_in_reference_benchmark'] for r in strict))
        worse=rows.copy();worse.loc[worse.method==ae.METHODS[0],'total_variation']=.25
        self.assertFalse(ae.paired_decision(worse,cells,patients)[0]['eligible'])
        lost=rows.copy();lost.loc[0,'evaluable']=False
        self.assertFalse(ae.paired_decision(lost,cells,patients)[0]['eligible'])
        high=cells.copy();high.loc[(high.method==ae.METHODS[0])&(high.true_fraction==0),'predicted_fraction']=.2
        high.loc[(high.method!=ae.METHODS[0])&(high.true_fraction==0),'predicted_fraction']=.01
        self.assertFalse(ae.paired_decision(rows,high,patients)[0]['eligible'])
        wrong=cells.copy();wrong.loc[0,'true_fraction']=.4
        with self.assertRaisesRegex(ValueError,'share truth'):ae.paired_decision(rows,wrong,patients)
        with self.assertRaisesRegex(ValueError,'Unpaired'):ae.paired_decision(rows.iloc[1:],cells,patients)


class IntegrationTests(unittest.TestCase):
    def test_small_cpu_training_reports_and_resume(self):
        ref,patient,classes=fixture()
        with tempfile.TemporaryDirectory(prefix='fig4-ae-integration-') as tmp:
            output=Path(tmp)/'run';incumbent=Path(tmp)/'incumbent'
            for name in ['models','provenance','source_data','cache','figures']:(output/name).mkdir(parents=True)
            for fold in range(3):
                folder=incumbent/'models'/f'fine_coverage_flat_fold{fold}_seed{20261122+fold}';folder.mkdir(parents=True)
                groups=np.flatnonzero((ref['role']=='train')&(ref['fold']!=fold))
                A=ae.previous.API.node_means(ref,ref['fine'],classes,groups)
                np.savez_compressed(folder/'features.npz',ix=np.arange(180),A=A,imputation=A.mean(1),supported=np.ones(3,bool),classes=np.array(classes))
                write_json(folder/'training.json',dict(inputs=dict(train_groups=ref['group'][groups].tolist(),validation_groups=[]),feature_file=stamp(folder/'features.npz')))
            args=launch.parser().parse_args(['--epochs','2','--minimum-epochs','1','--patience','2','--steps-per-epoch','2',
                '--batch-size','8','--max-features','180','--mixtures','8','--validation-mixtures','8','--final-seeds','1',
                '--hidden','16','--latent','8','--keep-fractions','.5','1'])
            config=launch.settings(args);args.output=output;args.identity='test-only';args.device='cpu'
            write_test_config(output,config)
            result=ae.run(args,ref,patient,incumbent)
            self.assertEqual(set(result['summary'][i]['method'] for i in range(3)),set(ae.METHODS))
            self.assertFalse(result['eligible'])
            with self.assertRaisesRegex(ValueError,'relative benchmark gates failed'):publication.checked_decision(output)
            self.assertTrue((output/'figures/Training_comparison.pdf').stat().st_size>10000)
            self.assertEqual(len(pd.read_csv(output/'source_data/training_epochs.csv')),8)
            proj=pd.read_csv(output/'source_data/patient_projections.tsv',sep='\t')
            self.assertTrue(proj.assessable.all());np.testing.assert_allclose(proj.groupby('sample').fraction.sum(),1,atol=1e-6)
            before={str(p):stamp(p)['sha256'] for p in (output/'models').glob('*/weights.pt')}
            repeat=ae.run(args,ref,patient,incumbent)
            self.assertEqual(result,repeat);self.assertEqual(before,{str(p):stamp(p)['sha256'] for p in (output/'models').glob('*/weights.pt')})
            (output/'source_data/patient_projections.tsv').write_text('corrupt')
            with self.assertRaisesRegex(ValueError,'Changed input'):ae.verify_completed(output)

    def test_publication_transaction_rolls_back_every_artifact(self):
        import blood_model_selection as api
        with tempfile.TemporaryDirectory(prefix='fig4-ae-rollback-') as tmp:
            root=Path(tmp)/'Fig4';candidate=Path(tmp)/'candidate';candidate.mkdir()
            for name in api.FILES:
                if name=='provenance/active_blood_model.json':continue
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(('original '+name).encode())
            write_json(root/'provenance/blood_model_display.json',dict(display_method='NNLS_matched_coverage_flat',experiment='test'))
            write_tsv(root/'source_data/blood_model_update/patient_projections.tsv',[dict(sample='a',cell_type='b',nnls_fraction=.5)])
            write_json(candidate/'promotion_decision.json',dict(eligible=True))
            original={name:(root/name).read_bytes() for name in api.FILES if (root/name).exists()}
            config=dict(incumbent=dict(display_identity=launch.display_identity(root)))
            def failing(cmd,**kw):
                (root/'Figure_4.pdf').write_bytes(b'partial output')
                raise subprocess.CalledProcessError(1,cmd)
            with patch.object(publication,'checked_decision',return_value=(config,{},{})):
                with self.assertRaises(subprocess.CalledProcessError):publication.publish(candidate,root,runner=failing)
            for name,value in original.items():self.assertEqual((root/name).read_bytes(),value,name)
            self.assertFalse((root/'provenance/active_blood_model.json').exists())
            self.assertEqual(json.loads((candidate/'figure_update.json').read_text())['status'],'rolled_back')

    def test_new_projection_export_keeps_previous_nnls_not_neural(self):
        palette=publication.read_tsv(ROOT/'source_data/blood_model_update/cell_palette.tsv')
        with tempfile.TemporaryDirectory(prefix='fig4-ae-display-') as tmp:
            root=Path(tmp)/'Fig4';folder=Path(tmp)/'candidate'
            classes=[r['cell_type'] for r in palette];samples=['test'+str(i) for i in range(12)]
            old=[];new=[]
            for sid in samples:
                for c in classes:
                    old.append(dict(sample=sid,cell_type=c,nnls_fraction=1/17,neural_fraction=.9,
                        nnls_reference_fit_min=1/17,nnls_reference_fit_max=1/17,nnls_supported=False))
                    new.append(dict(sample=sid,cell_type=c,parent='test',fraction=1/17,assessable=True,observed_regions=100,observed_CpGs=200))
            write_tsv(folder/'inputs/incumbent/patient_projections.tsv',old);write_tsv(folder/'inputs/incumbent/cell_palette.tsv',palette)
            write_tsv(folder/'source_data/patient_projections.tsv',new)
            for name in ['promotion_decision.json','report_complete.json','fit_complete.json','models/final_selected_features.npz']:
                p=folder/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
            config=dict(inputs=[]);receipt=dict(classes=classes,samples=samples,fitting_profiles=30,fitting_studies=['test'])
            decision=dict(inputs=[],supported_states=[],support_thresholds=dict(error_pp=10,false_positive_percent=10),
                summary=[dict(method=m,median_TV_pp=5,attempts=100) for m in ae.METHODS])
            selection=dict(experiment=str(folder),decision=stamp(folder/'promotion_decision.json'))
            with patch.object(publication,'checked_decision',return_value=(config,receipt,decision)):
                self.assertTrue(publication.prepare_selected(selection,root))
                output=publication.read_tsv(root/'source_data/blood_model_update/patient_projections.tsv')
                self.assertTrue(all(abs(float(r['comparison_fraction'])-1/17)<1e-9 for r in output))
                self.assertTrue(all('neural_fraction' not in r for r in output))
                display=json.loads((root/'provenance/blood_model_display.json').read_text())
                self.assertEqual(display['comparison_label'],'Previous NNLS')
                self.assertTrue(publication.validate_display(display,{(r['sample'],r['cell_type']):r for r in output}))


class RenderIntegrationTests(unittest.TestCase):
    def test_new_miniplots_csv_and_legend_in_temporary_output(self):
        spec=importlib.util.spec_from_file_location('ae_test_renderer',ROOT/'scripts/06_render.py')
        render=importlib.util.module_from_spec(spec);spec.loader.exec_module(render)
        # Use this experiment's frozen NNLS and candidate predictions, independent of the active figure.
        run = ROOT / 'blood_menet/autoencoder_nnls_runs/ready_20261127'
        incumbent = run / 'inputs/incumbent'
        original = {(r['sample'], r['cell_type']): r for r in render.read_tsv(incumbent / 'patient_projections.tsv')}
        proposed = {(r['sample'], r['cell_type']): r for r in render.read_tsv(run / 'source_data/patient_projections.tsv')}
        self.assertEqual(original.keys(), proposed.keys())
        render.BLOOD_RESULTS = {}
        for key, earlier in original.items():
            fit = proposed[key]
            render.BLOOD_RESULTS[key] = dict(earlier, comparison_fraction=earlier['nnls_fraction'],
                comparison_fit_min=earlier['nnls_reference_fit_min'], comparison_fit_max=earlier['nnls_reference_fit_max'],
                nnls_fraction=fit['fraction'], nnls_reference_fit_min=fit['fraction'], nnls_reference_fit_max=fit['fraction'],
                observed_regions_min=fit['observed_regions'], observed_CpGs_min=fit['observed_CpGs'])
        display=render.load_json(incumbent / 'display.json')
        display.update(kind=ae.KIND,status='benchmark_promoted_exploratory',display_method='AE_selected_NNLS',
            comparison_label='Previous NNLS',comparison_export_method='previous_NNLS',bar_label='AE-selected NNLS',
            comparison_range_type='previous NNLS reference-fit range',fitting_profiles=247,fitting_studies=['test']*9,
            supported_states=[],support_thresholds=dict(error_pp=10,false_positive_percent=10),attempts=1728,
            static_median_TV_pp=10,neural_median_TV_pp=20,incumbent_median_TV_pp=20,same_pool_median_TV_pp=15)
        render.BLOOD_DISPLAY=display;render.BLOOD_PROMOTED=True
        render.BLOOD_COMPARISON='previous_NNLS';render.BLOOD_METHOD='AE_selected_NNLS'
        inventory=render.read_tsv(render.SOURCES['library_inventory'])
        blood=[r['sample'] for r in inventory if r['domain']=='blood'];cns=[r['sample'] for r in inventory if r['domain']=='CNS']
        depth={r['sample']:r for r in render.read_tsv(render.SOURCES['depth'])}
        labels=render.load_json(render.SUPP/'inputs/menet_model_manifest.json')['cell_labels']
        lineages=render.read_tsv(render.SOURCES['broad_lineages']);native=render.read_tsv(render.SOURCES['native_composition'])
        fig=render.plt.figure(figsize=(24,22))
        bounds,shown=render.composition_panels(fig,blood,cns,lineages,native,{},labels,depth)
        for row in shown:
            candidate=render.BLOOD_RESULTS.get((row['sample'],row['cell_type'])) if row['level']=='fine' and row['domain']=='blood' else None
            row['comparison_method']='previous_NNLS' if candidate else 'NA'
            row['comparison_fraction']=render.comparator_value(candidate) if candidate else 'NA'
            row['accuracy_validated']=False
        caption=render.caption_text()
        self.assertIn('Black dots preserve the previous Figure 4 NNLS',caption)
        self.assertNotIn('Black neural dots',caption)
        self.assertIn('gray bars sum the fitted cell types within each lineage',caption)
        self.assertIn('Panel B gives the separate Nanomix lineage estimates',caption)
        with tempfile.TemporaryDirectory(prefix='fig4-ae-render-') as tmp:
            render.ROOT=Path(tmp)
            fig.savefig(Path(tmp)/'miniplots.svg');render.plt.close(fig)
            clinical_rows = render.read_tsv(render.donor_panel.ALL_DONORS)
            diagnoses = {row["sample"]: "Control" if row["group"].lower() == "control" else "ALL"
                         for row in clinical_rows}
            targets = list(dict.fromkeys(row["cell_type"] for row in render.read_tsv(render.donor_panel.ALL_INFLUENCE)))
            render.export_supplementary_csv(shown, [], inventory, depth, labels, {}, blood, cns, [],
                                            pd.DataFrame(), pd.read_csv(render.donor_panel.RESULTS, sep="\t").set_index("cell_type").iloc[:0],
                                            diagnoses, targets)
            text=(Path(tmp)/'miniplots.svg').read_text()
            self.assertEqual(text.count('id="blood-neural-point-'),204)
            self.assertIn('Previous NNLS',text);self.assertIn('AE-selected NNLS',text)
            table=pd.read_csv(Path(tmp)/'Supplementary_Table_Figure_4.csv')
            dots=table[table.record_type=='comparison_point'];self.assertEqual(len(dots),204)
            self.assertTrue((dots.method=='previous_NNLS').all())
            self.assertTrue(dots.range_type.str.startswith('previous NNLS').all())
            colored=table[(table.panel=='C')&(table.record_type=='composition_segment')]
            self.assertEqual(len(colored), 204)
            for row in colored.itertuples():
                self.assertAlmostEqual(row.fraction, float(proposed[row.sample, row.component]['fraction']))
            for row in dots.itertuples():
                self.assertAlmostEqual(row.fraction, float(original[row.sample, row.component]['nnls_fraction']))


if __name__=='__main__':unittest.main()
