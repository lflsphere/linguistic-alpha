from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))

from healthcare_phase2c import FIELDS, LM, FB, annual_folds, history, timestamp, load
from linguistic_alpha.models.healthcare_phase2c import (
    CONTROLS, Design, GRID, HistoricalSelection, Recipe, deserialize, interaction_names, serial,
)


class Phase2C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(842)
        cls.train=pd.DataFrame(rng.normal(size=(150,len(FIELDS))),columns=FIELDS)
        cls.x=pd.DataFrame(rng.normal(size=(70,len(FIELDS))),columns=FIELDS)
        cls.y=cls.train[LM[0]].to_numpy()+rng.normal(scale=.5,size=150)

    def test_version_sign_controls_and_interaction_universe(self):
        self.assertEqual((len(CONTROLS),len(LM),len(FB)),(16,9,13))
        self.assertIn('hedging_answers',LM)
        self.assertEqual(len(set(interaction_names(LM+FB))),88)
        self.assertIn('fb_sent_gap × sue',interaction_names(FB))
        self.assertEqual(len({x.split(':')[0] for x in GRID}),6)
        g,_=load()
        np.testing.assert_allclose(g.fb_sent_gap,g.fb_sent_prepared-g.fb_sent_answers,atol=1e-12,equal_nan=True)

    def test_fold_local_preprocessing_pca_residualization_and_screening(self):
        future=self.x*1000
        original=Design(self.train,self.x,FIELDS,self.y)
        shocked=Design(self.train,future,FIELDS,self.y)
        for k in original.preprocessing:
            np.testing.assert_array_equal(original.preprocessing[k],shocked.preprocessing[k])
        for r in (Recipe(raw=LM,transform='pca',dimension=4),Recipe(raw=FB,transform='residual'),
                  Recipe(raw=FB[:1],transform='residual'),
                  Recipe(raw=(LM[0],),terms=(interaction_names(LM)[0],))):
            orig,_=original.matrices(r)
            altered,_=shocked.matrices(r)
            np.testing.assert_array_equal(orig,altered)
        for cols,method in ((LM,'marginal'),(interaction_names(FB),'interaction')):
            original_pass,first=original.screen(cols,method,7)
            modified_pass,second=shocked.screen(cols,method,7)
            self.assertEqual(original_pass,modified_pass)
            np.testing.assert_array_equal(first,second)

    def test_maturity_and_later_labels_do_not_enter_annual_selection(self):
        g,cuts=load()
        quarter=pd.Period('2024Q1',freq='Q')
        boundary=quarter.start_time
        cutoff=cuts[quarter]
        fit,purged=history(g,'Rolling 5Y',boundary,cutoff,20)
        self.assertEqual(purged,1)
        self.assertTrue(fit.mature_20.lt(cutoff).all())
        changed=g.copy()
        changed.loc[changed.call_date.ge(boundary),'car_2_20'] *= -1e6
        altered,_=history(changed,'Rolling 5Y',boundary,cutoff,20)
        pd.testing.assert_frame_equal(fit,altered)
        for (a,b,t,_),(aa,bb,tt,_) in zip(annual_folds(fit,2024,20,cutoff),annual_folds(altered,2024,20,cutoff)):
            pd.testing.assert_frame_equal(a,aa)
            pd.testing.assert_frame_equal(b,bb)
            self.assertEqual(t,tt)
            self.assertTrue(a.mature_20.lt(t).all() and b.mature_20.lt(cutoff).all())
        self.assertEqual(timestamp('2024-01-02').isoformat(),'2024-01-02T21:00:00+00:00')

    def test_ensemble_and_frozen_recipe_conformance(self):
        left=Recipe('Ridge',(LM[0],))
        right=Recipe('Ridge_a10',(FB[0],))
        chosen=Recipe('Ensemble',members=(left,right))
        self.assertEqual(chosen,deserialize(serial(chosen)))
        for train in (self.train,self.train.iloc[10:]):
            first=Design(train,self.x,FIELDS,self.y[-len(train):])
            replay=Design(train,self.x,FIELDS,self.y[-len(train):])
            expected=(first.predict(left)+first.predict(right))/2
            np.testing.assert_array_equal(first.predict(chosen),expected)
            np.testing.assert_array_equal(first.predict(chosen),replay.predict(chosen))
        fold=Design(self.train,self.x,FIELDS,self.y)
        fake=[self.x[LM[0]].to_numpy()]*3
        selector=HistoricalSelection([fold]*3,fake,{})
        result=selector.grid('control-tie',algos=('Ridge','RidgeCV:1'))
        self.assertEqual(result.recipe.estimator,'Ridge')


if __name__=='__main__':
    unittest.main()
