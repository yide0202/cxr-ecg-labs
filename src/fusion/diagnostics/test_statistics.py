"""Synthetic-only U14 Step106 tests. No project predictions are loaded."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,confusion_matrix,brier_score_loss

SPEC=importlib.util.spec_from_file_location('u14_patient_statistics',Path(__file__).with_name('statistics.py'))
stats=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stats)


class StatisticsTests(unittest.TestCase):
    def assert_matches_sklearn(self,y,p,weights,z=None):
        observed=stats.weighted_metrics(y,p,weights,logits=z)
        for row,w in zip(observed,np.atleast_2d(weights)):
            pred=p>=.5
            tn,fp,fn,tp=confusion_matrix(y,pred,sample_weight=w,labels=[0,1]).ravel()
            expected=[roc_auc_score(y,p,sample_weight=w),average_precision_score(y,p,sample_weight=w),
                      f1_score(y,pred,sample_weight=w,zero_division=0),tp/(tp+fn),tn/(tn+fp),
                      brier_score_loss(y,p,sample_weight=w)]
            np.testing.assert_allclose(row[:6],expected,rtol=0,atol=2e-14)
            ece=0.
            for k in range(15):
                selected=(p>=k/15)&((p<(k+1)/15) if k<14 else (p<=1))
                if w[selected].sum():
                    ece+=w[selected].sum()/w.sum()*abs(np.average(p[selected],weights=w[selected])
                                                      -np.average(y[selected],weights=w[selected]))
            self.assertAlmostEqual(row[6],ece,places=13)
            logits=z if z is not None else np.log(p)-np.log1p(-p)
            loss=np.average(np.logaddexp(0,logits)-y*logits,weights=w)
            self.assertAlmostEqual(row[7],loss,places=13)

    def test_random_continuous_fractional_weights(self):
        rng=np.random.default_rng(4201)
        for n in (13,47,251):
            y=rng.integers(0,2,n)
            p=rng.uniform(.001,.999,n)
            w=rng.uniform(0,5,(31,n))
            self.assert_matches_sklearn(y,p,w)

    def test_tie_groups_zero_weights_and_endpoints(self):
        y=np.array([0,1,1,0,1,0,0,1,0,1])
        z=np.array([-1000,-1,-1,-1,0,0,1,1,1000,1000],dtype=float)
        p=expit(z)
        w=np.array([[1,1,1,1,1,1,1,1,1,1],[0,0,0,0,2,3,1,1,0,0],
                    [3,0,1,2,0,0,0,1,4,1]],dtype=float)
        self.assert_matches_sklearn(y,p,w,z)
        order=np.array([0,3,2,1,5,4,7,6,9,8])
        np.testing.assert_allclose(stats.weighted_metrics(y,p,w,logits=z),
            stats.weighted_metrics(y[order],p[order],w[:,order],logits=z[order]),atol=2e-14)

    def test_constant_score_baselines(self):
        y=np.array([0,1,0,0,1,0,0,0])
        p=np.full(8,.3)
        w=np.array([[1,2,3,4,5,6,7,8],[0,1,0,1,0,1,0,1]],dtype=float)
        result=stats.weighted_metrics(y,p,w)
        np.testing.assert_allclose(result[:,0],.5,atol=1e-15)
        np.testing.assert_allclose(result[:,1],w@y/w.sum(axis=1),atol=1e-15)
        self.assert_matches_sklearn(y,p,w)

    def test_exact_ece_bin_boundaries(self):
        p=np.arange(16,dtype=float)/15
        y=np.arange(16)%2
        p[0]=1e-16
        p[-1]=1-1e-16
        self.assert_matches_sklearn(y,p,np.ones((2,16)))

    def test_cluster_draws_keep_admissions_paired(self):
        ids=np.array([101,101,102,103,104,104,105])
        y=np.array([0,1,0,1,0,0,1])
        a=stats.patient_cluster_counts(y,ids,100,321)
        b=stats.patient_cluster_counts(y,ids,100,321)
        for x1,x2 in zip(a,b): np.testing.assert_array_equal(x1,x2)
        patients,inverse,counts,weights,rejected=a
        np.testing.assert_array_equal(counts.sum(axis=1),len(patients))
        np.testing.assert_array_equal(weights[:,0],weights[:,1])
        np.testing.assert_array_equal(weights[:,4],weights[:,5])
        self.assertTrue(((weights@y)>0).all())
        self.assertTrue(((weights@(1-y))>0).all())
        self.assertGreaterEqual(rejected,0)
        p=np.array([.1,.8,.2,.7,.4,.6,.9])
        batched=stats.weighted_metrics(y,p,weights)
        for j in range(10):
            repeated=np.repeat(np.arange(len(y)),weights[j])
            ref=stats.weighted_metrics(y[repeated],p[repeated],np.ones(len(repeated)))
            np.testing.assert_allclose(batched[j],ref[0],atol=2e-14)

    def test_single_class_is_explicitly_rejected(self):
        with self.assertRaisesRegex(ValueError,'Single-class'):
            stats.weighted_metrics(np.array([0,1]),np.array([.2,.8]),np.array([[1,0]]))

    def test_centered_test_not_uncentered_tail(self):
        draws=np.array([.19,.20,.21,.18,.22])
        self.assertEqual(stats.centered_bootstrap_pvalue(.20,draws),1/6)
        self.assertEqual(stats.centered_bootstrap_pvalue(0,np.array([-.1,.1,0,.03,-.03])),1)
        self.assertEqual(stats.centered_bootstrap_pvalue(.1,np.array([-.1,0,.1,.2,.3])),5/6)
        self.assertEqual(stats.centered_bootstrap_pvalue(.2,draws),stats.centered_bootstrap_pvalue(-.2,-draws))

    def test_holm_exact_fixed_and_unsorted_oracle(self):
        p=np.array([.01,.04,.03,.002])
        np.testing.assert_allclose(stats.holm_adjust(p),[.03,.06,.06,.008],atol=1e-15)
        rng=np.random.default_rng(12)
        p=rng.uniform(0,1,214)
        adjusted=stats.holm_adjust(p)
        order=np.argsort(p)
        for rank,i in enumerate(order):
            oracle=min(1.,max((len(p)-r)*p[j] for r,j in enumerate(order[:rank+1])))
            self.assertAlmostEqual(adjusted[i],oracle,places=14)
        self.assertTrue(np.all(adjusted>=p))

    def test_negative_rpd_and_seed_matching(self):
        point=np.ones((5,8))*.2
        reference=point.copy()
        reference[:,1]=np.array([.1,.2,.3,.4,.5])
        draw=np.repeat(point[None],4,axis=0)
        refdraw=np.repeat(reference[None],4,axis=0)
        result,boot=stats.add_rpd(point,draw,reference,refdraw)
        np.testing.assert_allclose(result[:,-2],[-1,0,1/3,.5,.6])
        self.assertNotAlmostEqual(result[:,-2].mean(),(reference[:,1].mean()-.2)/reference[:,1].mean())
        np.testing.assert_allclose(boot[0],result)

    def test_prespecified_family_and_views(self):
        self.assertEqual(len(stats.expected_keys()),102)
        keys=stats.comparison_keys()
        self.assertEqual(len(keys),107)
        self.assertEqual(sum(k[2]=='full_vs_single' for k in keys),9)
        self.assertEqual(sum(k[0][1]=='macro7' for k in keys),7)
        self.assertEqual(sum(k[0][1]=='missing6' for k in keys),7)
        self.assertEqual(sum(k[0][1]=='7comb' and k[0][2]=='111' for k in keys),7)
        self.assertEqual(len(keys)*len(stats.PRIMARY_METRICS),214)

    def test_full_synthetic_interface_and_macro_pairing(self):
        records=[]
        metric_rows=[]
        y=np.array([0,1,0,1,0,1])
        patients=np.array([10,10,20,30,40,50])
        ids=np.array(['a','b','c','d','e','f'])
        for i,key in enumerate(stats.expected_keys()):
            model,suite,combo,rate=key
            for s,seed in enumerate(stats.SEEDS):
                task=f'{i}_{seed}'
                z=np.array([-.8,.2,-.1,.6,-.9,.1])+(i%7)*.015+s*.007
                p=expit(z)
                mask=combo or '101'
                protocol='fixed_'+suite
                for j in range(6):
                    records.append(dict(model=model,suite=suite,requested_combination=combo,
                        missing_rate=rate,protocol=protocol,seed=seed,task_id=task,sample_id_hash=ids[j],
                        subject_id=patients[j],hadm_id=100+j,label=int(y[j]),probability=p[j],
                        logit=z[j],mask=mask,split='test'))
                values=stats.weighted_metrics(y,p,np.ones(6),logits=z)[0]
                metric_rows.extend(dict(task_id=task,seed=seed,metric=k,value=v)
                                   for k,v in zip(stats.METRICS,values))
        settings=dict(bootstrap_replicates=2000,bootstrap_seed=20260908,confidence_level=.95,
                      pvalue_method='centered_bootstrap',expected_primary_comparisons=214,holm_alpha=.05)
        summary,comparisons,arrays,weights,details=stats.compute(pd.DataFrame(records),pd.DataFrame(metric_rows),settings)
        self.assertEqual(len(summary),1180)
        self.assertEqual(len(comparisons),1070)
        self.assertEqual(int(comparisons.primary_comparison.sum()),214)
        self.assertEqual(arrays['bootstrap_per_seed'].shape,(118,2000,5,10))
        self.assertNotEqual(arrays['point_per_seed'].dtype,object)
        self.assertNotEqual(weights['sample_id_hash'].dtype,object)
        keys=[tuple(__import__('json').loads(v)) for v in arrays['group_keys_json']]
        view_index=keys.index(('proposed','macro7','',''))
        constituent_indices=[keys.index(('proposed','7comb',c,'')) for c in stats.COMBINATIONS]
        np.testing.assert_allclose(arrays['bootstrap_per_seed'][view_index],
            arrays['bootstrap_per_seed'][constituent_indices].mean(axis=0),atol=1e-15)
        reference_index=keys.index(('weighted_fusion','complete','111',''))
        np.testing.assert_array_equal(arrays['bootstrap_per_seed'][reference_index,:,:,-2:],0.)
        self.assertFalse(details['ensemble'])


if __name__=='__main__':
    unittest.main(verbosity=2)
