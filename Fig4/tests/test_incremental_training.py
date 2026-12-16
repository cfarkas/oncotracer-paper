import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'blood_menet/scripts'))
sys.path.insert(0,str(ROOT/'scripts'))
import incremental_references as refs
import incremental_assessment as assess
import blood_model_selection as publication


def matrix(study='OLD',identifier='old',value=.2):
    return dict(features=np.array(['chr1:0','chr1:1000','chr1:2000']),
                beta=np.array([[value,.3,.7]],np.float32),observations=np.ones((1,3),np.float32),
                id=np.array([identifier]),fine=np.array(['Naive B cell']),broad=np.array(['B cell']),
                study=np.array([study]),group=np.array([study+':donor1']),fold=np.array([-2]),
                role=np.array(['auxiliary_fine_reference']),kind=np.array(['sorted_primary']))


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name);self.base=matrix();self.extra=matrix('NEW','new',.6)
        self.registry=self.path/'registry';self.registry.mkdir()
        self.npz=self.path/'new.npz';np.savez_compressed(self.npz,**self.extra)
        evidence=self.path/'curation.txt';evidence.write_text('Reviewed coordinate, donor and sorted-cell metadata')
        self.bundle=dict(schema_version=1,status='ready',domain='blood',assembly='hg38',
            matrix=refs.stamp(self.npz),sources=[dict(url='https://example.test/source',sha256='a'*64)],
            publication_family_studies=['NEW'],review=dict(reviewer='test',date='2026-11-26',
            evidence=[refs.stamp(evidence)],**{k:True for k in refs.CHECKS}))
        self.downloads=[dict(url='https://example.test/source',sha256='a'*64,status='downloaded',
                             collection='blood',study='NEW',path=str(self.npz),bytes=1)]
        self.bundle_path=self.registry/'new.json';self.save()
    def save(self):self.bundle_path.write_text(json.dumps(self.bundle))
    def check_bundle(self):
        return refs.validate_bundle(self.bundle_path,self.base,self.downloads,{'OLD'},set(self.base['id']),
            set(self.base['group']),{refs.profile_digest(b,n) for b,n in zip(self.base['beta'],self.base['observations'])})
    def test_valid_independent_bundle(self):self.assertEqual(len(self.check_bundle()[0]['id']),1)
    def test_unfinished_download_rejected(self):
        self.downloads[0]['status']='downloading'
        with self.assertRaisesRegex(ValueError,'completed'):self.check_bundle()
    def test_missing_metadata_review_rejected(self):
        self.bundle['review']['donor_identity']=False;self.save()
        with self.assertRaisesRegex(ValueError,'review'):self.check_bundle()
    def test_publication_overlap_rejected(self):
        self.bundle['publication_family_studies'].append('OLD');self.save()
        with self.assertRaisesRegex(ValueError,'Publication'):self.check_bundle()
    def test_changed_file_rejected(self):
        self.npz.write_bytes(b'changed')
        with self.assertRaises((ValueError,RuntimeError)):self.check_bundle()
    def test_renamed_duplicate_rejected(self):
        self.extra['beta']=self.base['beta'].copy();np.savez_compressed(self.npz,**self.extra)
        self.bundle['matrix']=refs.stamp(self.npz);self.save()
        with self.assertRaisesRegex(ValueError,'Duplicated methylation'):self.check_bundle()
    def test_no_unreviewed_taxonomy_expansion(self):
        self.extra['fine']=np.array(['Unknown subtype']);np.savez_compressed(self.npz,**self.extra)
        self.bundle['matrix']=refs.stamp(self.npz);self.save()
        with self.assertRaisesRegex(ValueError,'taxonomy'):self.check_bundle()
    def test_source_accession_must_belong_to_reviewed_family(self):
        self.downloads[0]['study']='OTHER'
        with self.assertRaisesRegex(ValueError,'Source accession'):self.check_bundle()
    def test_new_inputs_have_strict_missingness(self):
        value=matrix();value['beta'][0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'Missingness'):refs.validate_matrix(value)
        refs.validate_matrix(value,allow_filtered_counts=True)
    def test_fitting_code_is_preserved_after_live_edit(self):
        source=self.path/'source.py';source.write_text('version=1')
        archived=refs.archive_code(self.path,[refs.stamp(source)])
        source.write_text('version=2')
        self.assertEqual(Path(archived[0]['path']).read_text(),'version=1')
        refs.verify(archived[0])
    def test_new_registry_bundles_enter_new_snapshot_only(self):
        seed=self.path/'seed';(seed/'inputs').mkdir(parents=True);(seed/'provenance').mkdir()
        np.savez_compressed(seed/'inputs/references.npz',**self.base)
        (seed/'inputs/patients.npz').write_bytes(b'patient fixture')
        (seed/'provenance/fine_reference_preparation.json').write_text(json.dumps(dict(outputs=[refs.stamp(seed/'inputs/references.npz')])))
        empty=self.path/'empty';empty.mkdir()
        with patch.object(refs,'SEED',seed),patch.object(refs,'BASE',seed),patch.object(refs,'catalog',return_value=self.downloads):
            first=refs.prepare(self.path/'first',empty)
            second=refs.prepare(self.path/'second',self.registry)
            unchanged=refs.prepare(self.path/'first',self.registry)
            self.bundle_path.unlink()
            retired=refs.prepare(self.path/'second',self.registry)
            self.assertEqual(retired['fitting_profiles'],2)
        self.assertEqual((first['fitting_profiles'],second['fitting_profiles'],unchanged['fitting_profiles']),(1,2,1))


def evaluation(error):
    mixtures=[];cells=[];classes=['Naive B cell','Erythroid progenitor']
    for fold in range(3):
        for rep in range(60):
            key=dict(task='fine',fold=fold,coverage_sample='sample',replicate=rep)
            mixtures.append(dict(**key,method='candidate',total_variation=error,evaluable=True,reason=''))
            truth=rep%2
            for i,c in enumerate(classes):
                cells.append(dict(**key,method='candidate',cell_type=c,true_fraction=float(i==truth),
                                  predicted_fraction=1-error if i==truth else error,evaluable=True))
    return pd.DataFrame(mixtures),pd.DataFrame(cells)


class PromotionTests(unittest.TestCase):
    def test_real_improvement_and_more_supported_types_pass(self):
        a,ca=evaluation(.02);b,cb=evaluation(.35)
        d=assess.compare(a,ca,b,cb);self.assertTrue(d['eligible']);self.assertEqual(len(d['supported_states']),2)
    def test_small_error_change_alone_does_not_pass(self):
        a,ca=evaluation(.25);b,cb=evaluation(.35)
        self.assertFalse(assess.compare(a,ca,b,cb)['eligible'])
    def test_same_performance_cannot_replace(self):
        a,ca=evaluation(.02)
        self.assertFalse(assess.compare(a,ca,a,ca)['eligible'])
    def test_changed_truth_rejected(self):
        a,ca=evaluation(.02);b,cb=evaluation(.35);cb.loc[0,'true_fraction']=.5
        with self.assertRaisesRegex(ValueError,'truth'):assess.compare(a,ca,b,cb)
    def test_missing_evaluation_case_rejected(self):
        a,ca=evaluation(.02);b,cb=evaluation(.35)
        with self.assertRaisesRegex(ValueError,'cases'):assess.compare(a.iloc[:-1],ca,b,cb)
    def test_claimed_lower_error_must_match_predictions(self):
        a,ca=evaluation(.02);b,cb=evaluation(.35);a['total_variation']=.001
        with self.assertRaisesRegex(ValueError,'Reported errors'):assess.compare(a,ca,b,cb)
    def test_failed_publication_rolls_back_every_changed_file(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'Fig4';root.mkdir();candidate=root/'candidate';candidate.mkdir()
            (candidate/'report_complete.json').write_text('{}');(candidate/'promotion_decision.json').write_text('{}')
            (root/'Figure_4.pdf').write_bytes(b'old figure')
            (root/'provenance').mkdir();active=root/'provenance/active_blood_model.json';active.write_text(json.dumps({'experiment':str(root/'old_candidate')}))
            def failed(*a,**k):
                (root/'Figure_4.pdf').write_bytes(b'broken figure')
                (root/'index.html').write_text('new incomplete page')
                raise subprocess.CalledProcessError(1,['render'])
            with patch.object(publication,'ROOT',root),patch.object(publication,'ACTIVE',active),patch.object(publication.assessment,'promotion_decision',return_value={'eligible':True}),patch.object(publication.subprocess,'run',side_effect=failed):
                with self.assertRaises(subprocess.CalledProcessError):publication.publish(candidate)
            self.assertEqual((root/'Figure_4.pdf').read_bytes(),b'old figure')
            self.assertEqual(json.loads(active.read_text())['experiment'],str(root/'old_candidate'));self.assertFalse((root/'index.html').exists())

class PublicationSuccessTests(unittest.TestCase):
    def test_successful_publish_keeps_backup_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'Fig4';root.mkdir();candidate=root/'candidate';candidate.mkdir()
            (candidate/'report_complete.json').write_text('{}');(candidate/'promotion_decision.json').write_text('{}')
            for name in publication.FILES[:5]:(root/name).write_text('original')
            active=root/'provenance/active_blood_model.json'
            calls=[]
            def success(*a,**k):
                calls.append(a[0]);(root/'Figure_4.pdf').write_text('new figure')
                (root/'provenance/validation.json').write_text('{"status":"passed"}')
            with patch.object(publication,'ROOT',root),patch.object(publication,'ACTIVE',active),patch.object(publication.assessment,'promotion_decision',return_value={'eligible':True}),patch.object(publication.subprocess,'run',side_effect=success):
                publication.publish(candidate);publication.publish(candidate)
            self.assertEqual(len(calls),4)
            self.assertEqual((candidate/'figure_update_backup/Figure_4.pdf').read_text(),'original')
            self.assertEqual(json.loads((candidate/'figure_update.json').read_text())['status'],'published')
            self.assertEqual(json.loads(active.read_text())['experiment'],str(candidate))

if __name__=='__main__':unittest.main()
