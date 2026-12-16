import sys,unittest,tempfile,subprocess,array,csv,importlib.util
from pathlib import Path
import numpy as np
import pysam
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common import *
from model import fit_counts,aggregate,native_parity,objective_gradient,canonical_reads

def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
extract=module('02_extract');prep=module('01_prepare')

class ScientificTests(unittest.TestCase):
    def test_confirmed_marrow_routes_by_specimen_not_classifier_score(self):
        self.assertEqual(prep.reference_domain({'sample':'LocalLocal2a9e7f04d339fba9','specimen_compartment':'Bone marrow'},'MARLIN'),'blood')
        self.assertEqual(prep.reference_domain({'sample':'LocalLocal2a9e7f04d339fba9','specimen_compartment':'Unrecorded'},'MARLIN'),'unresolved')
    def test_known_mixture_recovery(self):
        A=np.vstack([.9-.8*np.eye(6),.1+.8*np.eye(6)]);truth=np.array([.45,.20,.12,.10,.08,.05]);n=np.repeat(10000,12);m=np.round(n*(A@truth))
        f=fit_counts(A,m,n);np.testing.assert_allclose(f['fractions'],truth,atol=1e-4)
        self.assertEqual(f['contrast_rank'],5)
    def test_native_likelihood(self):
        A=np.array([[.1,.9],[.8,.2],[.2,.5]]);m=np.array([1,8,4]);n=np.array([10,12,8]);w=np.array([.4,.6])
        self.assertLess(native_parity(A,m,n,w,.05)['absolute_difference'],1e-8)
    def test_analytic_gradient(self):
        A=np.array([[.1,.8],[.6,.3],[.9,.2]]);m=np.array([2,7,8]);n=np.array([10,10,10]);w=np.array([.4,.6]);v,g=objective_gradient(w,A,m,n,.02);eps=1e-6
        numeric=np.array([(objective_gradient(w+eps*np.eye(2)[i],A,m,n,.02)[0]-objective_gradient(w-eps*np.eye(2)[i],A,m,n,.02)[0])/(2*eps) for i in range(2)])
        np.testing.assert_allclose(g,numeric,rtol=1e-6)
    def test_unidentifiable_reference_is_detected(self):
        f=fit_counts(np.array([[.2,.2],[.8,.8]]),[2,8],[10,10]);self.assertEqual(f['contrast_rank'],0)
    def test_no_observation_has_no_estimate(self):self.assertIsNone(fit_counts(np.array([[.2,.8]]),[0],[0]))
    def test_invalid_counts_rejected(self):
        with self.assertRaises(ValueError):fit_counts(np.array([[.2,.8]]),[11],[10])
    def test_molecule_weights_keep_linked_CpGs_together(self):
        z={'read_idx':np.array([0,0,1]),'marker_idx':np.array([0,1,1]),'n80':np.array([5,8,7]),'m80':np.array([4,6,2])}
        m,n=aggregate(z,2,weights=np.array([2,0]));np.testing.assert_array_equal(n,[10,16]);np.testing.assert_array_equal(m,[8,12])
    def test_resampling_is_invariant_to_stream_order(self):
        z={'read_idx':np.array([0,0,1,2]),'marker_idx':np.array([0,1,1,0]),'n80':np.array([5,8,7,4]),'m80':np.array([4,6,2,0])}
        other={k:v[[2,3,0,1]] for k,v in z.items()};other['read_idx']=np.array([5,9,3,3])
        outputs=[]
        for data in [z,other]:
            ids=canonical_reads(data);weights=np.zeros(int(data['read_idx'].max())+1);weights[ids]=[0,2,1];outputs.append(aggregate(data,2,weights=weights))
        for a,b in zip(*outputs):np.testing.assert_array_equal(a,b)
    def test_reverse_strand_CpG(self):
        r=dict(mod_code='m',canonical_base='C',modified_primary_base='C',ref_position='101',ref_mod_strand='-',chrom='chr1')
        self.assertEqual(extract.normalized_cpg(r),('chr1',100))
    def test_confidence_ambiguity_is_not_unmethylated(self):
        self.assertEqual(extract.confidence_counts(.5),[0]*6);self.assertEqual(extract.confidence_counts(.95),[1]*6);self.assertEqual(extract.confidence_counts(.05),[1,0,1,0,1,0])
    def test_interval_edges_do_not_admit_adjacent_CpG(self):
        idx=extract.MarkerIndex([dict(chrom='chr1',start=100,end=102)])
        self.assertEqual(idx.hit('chr1',100),0);self.assertIsNone(idx.hit('chr1',101));self.assertIsNone(idx.hit('chr1',99))
    def test_overlapping_reference_markers_removed(self):
        rows=[dict(chrom='chr1',start=10,end=20,marker_id='a'),dict(chrom='chr1',start=15,end=18,marker_id='b'),dict(chrom='chr1',start=20,end=22,marker_id='c')]
        keep,excluded=prep.nonoverlapping(rows);self.assertEqual([r['marker_id'] for r in keep],['a','c']);self.assertEqual(excluded,['b'])
    def test_native_modkit_combines_hmC_and_preserves_unknowns(self):
        with tempfile.TemporaryDirectory(prefix='fig4-test-') as temp:
            root=Path(temp);seq='AACGAAACGAA';ref=root/'ref.fa';ref.write_text('>chr1\n'+'A'*10+seq+'A'*79+'\n');pysam.faidx(str(ref))
            bam=root/'reads.bam';header=dict(HD={'VN':'1.6','SO':'coordinate'},SQ=[{'SN':'chr1','LN':100}])
            with pysam.AlignmentFile(bam,'wb',header=header) as h:
                for name,flag,mode in [('forward_dot',0,'.'),('forward_unknown',0,'?'),('reverse_dot',16,'.')]:
                    a=pysam.AlignedSegment();a.query_name=name;a.query_sequence=seq;a.flag=flag;a.reference_id=0;a.reference_start=10;a.mapping_quality=60;a.cigar=[(0,len(seq))];a.query_qualities=pysam.qualitystring_to_array('?'*len(seq));a.set_tag('MM','C+mh'+mode+',0;');a.set_tag('ML',array.array('B',[179,64]));h.write(a)
            converted=root/'combined.bam'
            subprocess.run(['modkit','adjust-mods','--convert','h','m','--suppress-progress',str(bam),str(converted)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            out=root/'calls.tsv';subprocess.run(['modkit','extract','full','--reference',str(ref),'--cpg','--mapped-only','--suppress-progress',str(converted),str(out)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            counts={}
            for r in read_tsv(out):
                cp=extract.normalized_cpg(r)
                if cp is None:continue
                self.assertEqual(ref.read_text()[0],'>');self.assertIn(cp[1],[12,17]);counts[(r['read_id'],cp[1])]=extract.confidence_counts(float(r['mod_qual']))[2:4]
            self.assertEqual(len(counts),5)
            self.assertEqual(counts[('forward_dot',12)],[1,1]);self.assertEqual(counts[('forward_dot',17)],[1,0])
            self.assertNotIn(('forward_unknown',17),counts)
            self.assertEqual(counts[('reverse_dot',17)],[1,1]);self.assertEqual(counts[('reverse_dot',12)],[1,0])
if __name__=='__main__':unittest.main()
