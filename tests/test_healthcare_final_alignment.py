from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from healthcare_final_alignment import choose_d
from linguistic_alpha.models.healthcare_phase2c import Evaluated, HistoricalSelection, Recipe


LM = ('lm',)
FB = ('fb',)
TARGET = np.arange(8)
SCRAMBLED = np.array([2, 7, 3, 0, 4, 1, 6, 5])


class HistoricalFold:
    def __init__(self, allow_joint):
        self.allow_joint = allow_joint

    def screen(self, names, kind, limit):
        assert kind == 'interaction' and len(names) == 8 and limit == 26
        active = np.asarray([self.allow_joint and name == 'lm × sue' for name in names])
        return set(np.array(names)[active]), active.astype(float)

    def predict(self, recipe):
        if recipe.members:
            return np.mean([self.predict(member) for member in recipe.members], axis=0)
        if recipe.terms:
            return TARGET
        if recipe.raw == LM:
            return SCRAMBLED + .5
        if recipe.raw == FB:
            return SCRAMBLED - .5
        return -TARGET


def run_case(allow_joint):
    folds = [HistoricalFold(allow_joint) for _ in range(3)]
    selector = HistoricalSelection(folds, [TARGET]*3, {})
    recipes = {'A': Evaluated(Recipe(), -1., 'A.controls'),
               'B': Evaluated(Recipe(), 0., 'B.standard'),
               'C': Evaluated(Recipe(), 0., 'C.standard'),
               'B v2': Evaluated(Recipe(raw=LM), 0., 'B v2.advanced'),
               'C v2': Evaluated(Recipe(raw=FB), 0., 'C v2.advanced')}
    try:
        winner, joint, ensemble = choose_d(selector, recipes, LM, FB)
    finally:
        selector.fold_scores.cache_clear()
    assert ensemble.recipe.members == (recipes['B v2'].recipe, recipes['C v2'].recipe)
    np.testing.assert_array_equal(folds[0].predict(ensemble.recipe), SCRAMBLED)
    return winner, joint, ensemble


def test_combined_model_selects_the_historical_cv_winner():
    chosen, joint, ensemble = run_case(True)
    assert joint.score > ensemble.score and chosen == joint
    assert chosen.recipe.terms == ('lm × sue',)


def test_controls_only_joint_is_not_a_combined_candidate():
    chosen, joint, ensemble = run_case(False)
    assert not joint.recipe.terms and chosen == ensemble
