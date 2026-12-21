"""Regression checks for contracts, leakage and numerical reproducibility of the release."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from scipy.special import logsumexp
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from . import data, evaluate, forecast, freeze, geography, inference, metrics, model, search, selection
from .data import Batch, DEV, TEST, FEATURES, KEY, OUT
from .stability import align


class Phase3Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=threadpool_limits(limits=1)
        cls.lock,cls.rule=forecast.verify_decisions()
        cls.dev=data.read_years(DEV)
        cls.future=data.read_years(TEST)
        cls.prep=data.fit_preprocessor(cls.dev)
        cls.train=data.batch(cls.dev,cls.prep)
        cls.test=data.batch(cls.future,cls.prep)
        cls.primary=cls.lock["primary"]
        cls.m,cls.order=inference.load_model(OUT,cls.lock["models"][cls.primary],cls.prep)

    @classmethod
    def tearDownClass(cls):
        cls.threads.restore_original_limits()

    def test_release_checksums(self):
        record=evaluate.verify_release()
        self.assertEqual((record["training_fires"],record["holdout_fires"]),(154,160))
        self.assertEqual((record["training_steps"],record["holdout_steps"]),(7890,6355))
        self.assertEqual(len(record["sha256"]),len(evaluate.REPORTS)+1)
        from .export_review import verify_supplement
        verify_supplement()
        split=pd.read_csv(OUT/"split_manifest.csv")
        self.assertTrue(split.fire_id.is_unique)
        for part,seq in (("train",self.train),("holdout",self.test)):
            g=split[split.partition.eq(part)]
            np.testing.assert_array_equal(g.fire_id,seq.ids)
            np.testing.assert_array_equal(g.row_start,seq.starts)
            np.testing.assert_array_equal(g.row_stop_exclusive,seq.starts+seq.lengths)
            with np.load(OUT/f"{part}_inputs.npz",allow_pickle=False) as a:
                np.testing.assert_array_equal(seq.X,a["X"])
                np.testing.assert_array_equal(seq.lengths,a["lengths"])
                self.assertEqual(a["partition"].item(),part)
        for year in search.FOLDS:
            assigned=split[f"fold_{year}"]
            self.assertTrue(assigned.eq("fit").eq(split.season.lt(year)).all())
            self.assertTrue(assigned.eq("validate").eq(split.season.eq(year)).all())

    def test_reject_mixed_load_or_fit(self):
        with self.assertRaises(ValueError):
            data.read_years((2023,2024))
        with self.assertRaises(ValueError):
            data.fit_preprocessor(self.future)
        with self.assertRaises(ValueError):
            forecast.train_references(self.future,self.test,10)
        with self.assertRaises(ValueError):
            list(search.make_folds(self.future))
        with self.assertRaises(ValueError):
            data.separate(self.dev,self.dev)

    def test_time_and_event_gaps(self):
        data.separate(self.dev,self.future)
        self.assertFalse(set(self.train.ids) & set(self.test.ids))
        overlap=self.future.copy()
        overlap["step_start_utc"]=self.dev.step_end_utc.max()+pd.Timedelta(days=6)
        with self.assertRaises(ValueError):
            data.separate(self.dev,overlap)
        for train_year in search.FOLDS:
            data.separate(self.dev[self.dev.season<train_year],self.dev[self.dev.season==train_year])

    def test_reject_bad_keys_and_cadence(self):
        small=self.dev.iloc[:16].copy()
        self.assertGreater(small.groupby("fire_id").size().max(),2)
        for broken in (pd.concat([small,small.iloc[:1]]),small.iloc[::-1],small.drop(index=1)):
            with self.assertRaises(ValueError):
                data.check_rows(broken)
        for col,delta in [("step_end_utc",pd.Timedelta(hours=1)),("delta_area_ha",.81),("n_cum_cells",1)]:
            broken=small.copy()
            broken.loc[0,col]+=delta
            with self.assertRaises(ValueError):
                data.check_rows(broken)

    def test_feature_allowlist_ignores_outcomes(self):
        altered=self.dev.copy()
        altered["ndvi_latest"]=999.
        altered["dnbr"]=-1.e6
        altered["end_area_ha"]=1.e9
        altered["hotspot_count_nrt"]=888
        altered["temperature_2m_max"]=-55.
        self.assertEqual(FEATURES,["area","shift","hotspots","vpd","gust","rain7","slope"])
        pd.testing.assert_frame_equal(data.physical(self.dev),data.physical(altered))
        self.assertTrue(np.isfinite(self.train.X).all() and np.isfinite(self.test.X).all())
        np.testing.assert_allclose(self.train.X.mean(axis=0),0,atol=1e-12)
        np.testing.assert_allclose(self.train.X.std(axis=0),1,atol=1e-12)

    def test_structural_zero_and_missing_are_different(self):
        x=data.physical(self.dev)
        self.assertEqual(x.slope.isna().sum(),250)
        self.assertEqual(x.area.eq(0).sum(),968)
        self.assertEqual(x.hotspots.eq(0).sum(),3861)
        self.assertTrue((x.loc[self.dev.n_cum_cells.eq(self.dev.n_new_cells),"shift"]==0).all())
        self.assertEqual(data.physical(self.future).slope.isna().sum(),143)
        wrong=self.dev.copy()
        wrong.loc[0,"vpd_max"]=-1
        with self.assertRaises(ValueError):
            data.physical(wrong)
        missing=self.dev.copy()
        missing["vpd_max"]=np.nan
        with self.assertRaises(ValueError):
            data.fit_preprocessor(missing)

    def test_validation_poisoning_cannot_change_earlier_fit(self):
        # Perturb a later season heavily, including an infinity to exercise imputation.
        corrupted=self.dev.copy()
        corrupted.loc[corrupted.season.eq(2023),"wind_gusts_10m_max"]=1.e6
        corrupted.loc[corrupted.season.eq(2023),"vpd_max"]=np.inf
        clean=list(search.make_folds(self.dev))[-1]
        changed=list(search.make_folds(corrupted))[-1]
        np.testing.assert_array_equal(clean[1].X,changed[1].X)
        pd.testing.assert_frame_equal(clean[3],changed[3])
        self.assertFalse(np.allclose(clean[2].X,changed[2].X))
        self.assertTrue(np.isfinite(changed[2].X).all())
        fit=self.dev[self.dev.season<2023]
        local=data.fit_preprocessor(fit)
        j=FEATURES.index("vpd")
        z=(local[0].statistics_[j]-local[-1].mean_[j])/local[-1].scale_[j]
        np.testing.assert_allclose(changed[2].X[:,j],z,atol=1e-10)

    def test_different_folds_get_different_transforms(self):
        prep=pd.read_csv(OUT/"fold_preprocessing.csv")
        full=data.scale_table(self.dev,self.prep)
        for year,train,valid,tab in search.make_folds(self.dev):
            self.assertFalse(set(train.ids) & set(valid.ids))
            recorded=prep[prep.validation.eq(year)].reset_index(drop=True)
            pd.testing.assert_frame_equal(tab,recorded[tab.columns],check_exact=False,atol=1e-12)
            self.assertFalse(np.array_equal(tab.log_mean,full.log_mean))

    def test_seed_and_order_choice(self):
        runs=pd.read_csv(OUT/"validation_restarts.csv",dtype={"error":"string","warnings":"string"})
        by_fire=pd.read_csv(OUT/"validation_fire_ll.csv")
        self.assertEqual(len(runs),576)
        self.assertEqual(set(by_fire.year),set(search.FOLDS))
        self.assertFalse(set(by_fire.fire_id) & set(self.test.ids))
        folds,ranking=selection.summarize(runs,by_fire)
        self.assertEqual(len(ranking),48)
        self.assertEqual(int(ranking.passes.sum()),35)
        r=ranking.loc[ranking.shortlist].iloc[0]
        self.assertEqual(f"{r.covariance}_{r.k}",self.primary)
        for (cov,k),f in folds.groupby(["covariance","k"]):
            if not f.pass_fold.all():
                self.assertFalse(ranking[(ranking.covariance==cov)&(ranking.k==k)].passes.iloc[0])
        self.assertEqual(set(freeze.initial_configs(ranking)),
                         {(r["covariance"],r["k"]) for r in self.lock["models"].values()})
        # A corrupted restart selection must be detected.
        shuffled=runs.copy()
        mask=shuffled.picked & shuffled.covariance.eq("diag") & shuffled.k.eq(12)
        shuffled.loc[mask,"picked"]=False
        with self.assertRaises(ValueError):
            selection.fold_summary(shuffled)

    def test_parameter_counts_and_variances(self):
        expected={(1,"diag"):14,(1,"tied"):35,(6,"full"):245,(8,"diag"):175,(12,"diag"):311}
        for pair,n in expected.items():
            self.assertEqual(model.parameters(*pair),n)
        for info in self.lock["models"].values():
            m,_=inference.load_model(OUT,info,self.prep)
            np.testing.assert_allclose(m.transmat_.sum(axis=1),1,atol=1e-10)
            self.assertAlmostEqual(m.startprob_.sum(),1)
            self.assertGreaterEqual(np.linalg.eigvalsh(m.covars_).min(),.04-1e-9)
        self.assertTrue(np.all(np.diff(self.m.means_[self.order,0])>=0))

    def test_causal_prefix_and_sequence_resets(self):
        alpha,ll=inference.filter_forward(self.m,self.test)
        self.assertAlmostEqual(float(ll.sum()),float(self.m.score(self.test.X,lengths=self.test.lengths)),places=6)
        for start,n in zip(self.test.starts,self.test.lengths):
            length=min(n,8)
            prefix=Batch(self.test.X[start:start+length],np.array([length]),np.array(["one"]))
            a,l=inference.filter_forward(self.m,prefix)
            np.testing.assert_allclose(a,alpha[start:start+length],atol=1e-11,rtol=1e-11)
            np.testing.assert_allclose(l,ll[start:start+length],atol=1e-10)
        # Verify the entire posterior at the final step of each independent fire.
        smooth=self.m.score_samples(self.test.X,lengths=self.test.lengths)[1]
        ends=np.cumsum(self.test.lengths)-1
        np.testing.assert_allclose(smooth[ends],alpha[ends],atol=1e-9)

    def test_likelihood_by_exhaustive_two_step_sum(self):
        # Independent SciPy check enumerating all 144 state pairs in one short sequence.
        obs=self.test.X[:2]
        densities=np.array([multivariate_normal.logpdf(obs,mean=mu,cov=cov)
                             for mu,cov in zip(self.m.means_,self.m.covars_)])
        with np.errstate(divide="ignore"):
            joint=(np.log(self.m.startprob_)+densities[:,0])[:,None]+np.log(self.m.transmat_)+densities[:,1]
        self.assertAlmostEqual(float(logsumexp(joint)),self.m.score(obs,lengths=[2]),places=9)

    def test_label_permutation(self):
        pred=self.m.predict(self.train.X,lengths=self.train.lengths)
        swapped=np.roll(np.arange(self.m.n_components),4)[pred]
        self.assertEqual(adjusted_rand_score(pred,swapped),1.)
        np.testing.assert_array_equal(align(pred,swapped,self.m.n_components),1.)

    def test_targets_never_cross_boundaries(self):
        cut=freeze.threshold(self.dev)
        self.assertEqual(cut,self.rule["reference"]["cut_ha"])
        for g,seq,count in [(self.dev,self.train,7736),(self.future,self.test,6195)]:
            valid,y=forecast.outcomes(g,cut)
            np.testing.assert_array_equal(np.flatnonzero(~valid),np.cumsum(seq.lengths)-1)
            self.assertEqual(len(y),count)
            np.testing.assert_array_equal(y,g.loc[g.step.gt(0),"delta_area_ha"].to_numpy()>cut)
        oof=pd.read_csv(OUT/"oof_decisions.csv")
        for yr in search.FOLDS:
            np.testing.assert_allclose(oof[oof.season==yr].cut_ha,freeze.threshold(self.dev[self.dev.season<yr]))
        for label in ("hmm","logistic","prevalence"):
            self.assertAlmostEqual(forecast.f1_cut(oof.extreme_next,oof[label]),
                                   self.rule["decision_thresholds"][label])

    def test_release_state_linkage_and_probabilities(self):
        states=pd.read_parquet(OUT/"states_12h.parquet")
        pd.testing.assert_frame_equal(states[KEY],pd.concat([self.dev[KEY],self.future[KEY]],ignore_index=True))
        for name in ("filtered_","smoothed_"):
            probs=states.filter(regex="^"+name).to_numpy()
            self.assertEqual(probs.shape,(14245,12))
            np.testing.assert_allclose(probs.sum(axis=1),1,atol=1e-9)
            self.assertTrue((probs>=0).all())
        expected=geography.sample_link(states)
        self.assertEqual(len(expected),235307)
        pd.testing.assert_frame_equal(expected,pd.read_parquet(OUT/"pixel_state_keys.parquet"))

    def test_spatial_subset_is_whole_fires(self):
        overlap=geography.overlap_annual(self.dev,self.future)
        pd.testing.assert_frame_equal(overlap,pd.read_csv(OUT/"spatial_overlap.csv"),check_exact=False)
        self.assertEqual(overlap.fire_id.nunique(),len(self.test.ids))
        self.assertEqual(overlap.spatially_disjoint.sum(),131)
        excluded=overlap.loc[~overlap.spatially_disjoint,"fire_id"]
        kept=self.future[~self.future.fire_id.isin(excluded)]
        self.assertEqual((kept.fire_id.nunique(),len(kept)),(131,3680))

    def test_map_allocation_preserves_footprints(self):
        from .footprint import allocation,attach_probabilities
        states=pd.read_parquet(OUT/"states_12h.parquet")
        steps=pd.concat([self.dev,self.future],ignore_index=True)
        allocations,summary=allocation(states,steps)
        self.assertEqual(len(allocations),314*12)
        self.assertFalse(allocations.isna().any().any())
        for col in ["path_area_ha", "expected_area_ha"]:
            np.testing.assert_allclose(allocations.groupby("fire_id")[col].sum(),
                                       steps.groupby("fire_id").delta_area_ha.sum(),rtol=1.e-8)
        pd.testing.assert_frame_equal(summary,pd.read_csv(OUT/"area_by_state.csv"),check_exact=False)
        original=pd.read_parquet(OUT/"pixel_state_keys.parquet")
        linked=pd.read_parquet(OUT/"pixel_growth_state.parquet")
        pd.testing.assert_frame_equal(attach_probabilities(original,states),linked)

    def test_bootstrap_replay(self):
        scores=pd.read_csv(OUT/"ll_by_fire.csv")
        scores=scores[scores.partition.eq("holdout")]
        diff=metrics.boot_ratio(scores[self.primary]-scores.diag_8,scores.steps)
        contrast=pd.read_csv(OUT/"contrasts.csv")
        row=contrast[(contrast.group=="holdout")&(contrast.reference=="diag_8")].iloc[0]
        for key,value in diff.items():
            self.assertAlmostEqual(row[key],value,places=7)


if __name__=="__main__":
    unittest.main(verbosity=2)

