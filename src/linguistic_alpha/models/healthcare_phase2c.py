"""Fold-local estimators and historical selection for Healthcare Phase 2C."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import json

import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.preprocessing import StandardScaler


CONTROLS = ('sue', 'surprise_pct', 'vol_pre', 'car_-1_1', 'mom', 'bm', 'size', 'dispersion',
            'avg_answer_words', 'words_prepared', 'words_questions', 'words_answers', 'n_questions',
            'n_answers', 'n_analysts', 'prior_calls_observed')
LOG = ('words_prepared', 'words_answers', 'words_questions', 'avg_answer_words', 'n_analysts')
FINANCIAL = CONTROLS[:4]
GAIN = .001
TIE = 1e-12
SEED = 18431
# The six named historical families. RidgeCV becomes seven fixed, chronologically
# evaluated alphas, so there is no leave-one-out selection inside a fitting fold.
GRID = {'Ridge': dict(alpha=1.), 'Ridge_a5': dict(alpha=5.), 'Ridge_a10': dict(alpha=10.),
        **{f'RidgeCV:{a:g}': dict(alpha=a) for a in (.1, .5, 1., 5., 10., 50., 100.)},
        'ElasticNet': dict(alpha=.01, l1_ratio=.5, max_iter=5000),
        'EN_strong': dict(alpha=.05, l1_ratio=.7, max_iter=5000)}
XGB = {f'XGB_depth_{depth}': dict(max_depth=depth, eta=.05, min_child_weight=8,
                                 reg_lambda=10., tree_method='hist', nthread=1, seed=SEED,
                                 objective='reg:squarederror', rounds=40) for depth in (1, 2)}
SETTINGS = (('A_primary', 'Rolling 5Y', 20, 'Quarterly'),
            ('B_rolling10', 'Rolling 10Y', 20, 'Quarterly'),
            ('B_expanding', 'Expanding', 20, 'Quarterly'),
            ('C_annual', 'Rolling 5Y', 20, 'Annual'),
            ('D_short', 'Rolling 5Y', 5, 'Quarterly'))
MAIN = ('A', 'B', 'B*', 'B v2', 'C', 'C*', 'C v2', 'D1', 'D2', 'D3')
CONTRASTS = (('B','A'), ('B*','A'), ('B v2','A'), ('B v2','B'), ('C','A'), ('C*','A'),
             ('C v2','A'), ('C v2','C'), ('C','B'), ('D1','A'), ('D1','B'), ('D1','C'),
             ('D1','C*'), ('D2','D1'), ('D3','D3 LM'), ('D3','D3 FinBERT'), ('D2','C'),
             ('D2','C v2'), ('D3','C'), ('D3','C v2'))


@dataclass(frozen=True)
class Recipe:
    estimator: str = 'Ridge'
    raw: tuple = ()
    terms: tuple = ()
    transform: str = 'raw'
    dimension: int = 0
    members: tuple = ()


def serial(recipe):
    return json.dumps(asdict(recipe), separators=(',', ':'))


def deserialize(text):
    d = json.loads(text)

    def build(value):
        return Recipe(value['estimator'], tuple(value['raw']), tuple(value['terms']), value['transform'],
                      value['dimension'], tuple(build(x) for x in value['members']))

    return build(d)


def interaction_names(language):
    return tuple(f'{field} × {control}' for field, control in product(language, FINANCIAL))


def ic(prediction, target):
    p, y = rankdata(prediction), rankdata(target)
    p, y = p - p.mean(), y - y.mean()
    den = np.linalg.norm(p) * np.linalg.norm(y)
    return float(p @ y / den) if den else np.nan


class Design:
    """Fit transformations on history and project a separate predictor-only frame."""

    def __init__(self, train, evaluate, fields, y):
        self.fields = tuple(fields)
        self.position = {c: i for i, c in enumerate(fields)}
        tr, ev = train[list(fields)].to_numpy(float, copy=True), evaluate[list(fields)].to_numpy(float, copy=True)
        for name in LOG:
            i = self.position[name]
            tr[:, i], ev[:, i] = np.log1p(np.maximum(tr[:, i], 0)), np.log1p(np.maximum(ev[:, i], 0))
        tr[:, np.isnan(tr).all(axis=0)] = 0.
        low, median, high = np.nanquantile(tr, [.01, .5, .99], axis=0)
        tr, ev = (np.where(np.isnan(x), median, np.clip(x, low, high)) for x in (tr, ev))
        scaler = StandardScaler().fit(tr)
        self.train, self.val = scaler.transform(tr), scaler.transform(ev)
        self.preprocessing = dict(low=low, median=median, high=high, mean=scaler.mean_, scale=scaler.scale_)
        self.n = len(y)
        self.y = rankdata(y)
        self.zero_cutoff = float(np.sum(np.asarray(y) <= 0)) + .5
        self.majority_positive = bool(np.mean(np.asarray(y) > 0) >= .5)
        self.cache = {}
        self.transform_cache = {}

    def columns(self, names):
        return [self.position[x] for x in names]

    def interaction(self, names):
        key = ('terms', names)
        if key not in self.transform_cache:
            components = [x.split(' × ') for x in names]
            left, right = (self.columns(list(side)) for side in zip(*components))
            train, val = (v[:, left] * v[:, right] for v in (self.train, self.val))
            s = StandardScaler().fit(train)
            self.transform_cache[key] = (s.transform(train), s.transform(val))
        return self.transform_cache[key]

    def matrices(self, recipe):
        raw = self.columns(recipe.raw)
        controls = [self.train[:, :16], self.val[:, :16]]
        key = (recipe.transform, recipe.raw, recipe.dimension)
        if key not in self.transform_cache:
            tr, val = self.train[:, raw], self.val[:, raw]
            if recipe.transform == 'pca':
                pca = PCA(n_components=recipe.dimension, svd_solver='full').fit(tr)
                tr, val = pca.transform(tr), pca.transform(val)
            if recipe.transform == 'residual':
                regression = Ridge(alpha=1.).fit(controls[0], tr)
                tr, val = (v - regression.predict(x).reshape(len(x), len(raw))
                           for v, x in zip((tr, val), controls))
                scale = StandardScaler().fit(tr)
                tr, val = scale.transform(tr), scale.transform(val)
            self.transform_cache[key] = (tr, val)
        extras = self.transform_cache[key]
        terms = self.interaction(recipe.terms) if recipe.terms else (self.train[:, :0], self.val[:, :0])
        return tuple(np.column_stack(parts) for parts in zip(controls, extras, terms))

    def screen(self, names, kind, limit):
        if kind == 'interaction':
            matrix = self.interaction(names)[0]
        else:
            matrix = self.train[:, self.columns(names)]
        x = self.train[:, :16]
        y = (self.y - .5) / self.n
        residual = y - Ridge(alpha=1.).fit(x, y).predict(x)
        if kind == 'interaction':
            weights = Lasso(alpha=.008, max_iter=5000).fit(matrix, residual).coef_
        else:
            residualized = matrix - Ridge(alpha=1.).fit(x, matrix).predict(x)
            norms = np.linalg.norm(residualized, axis=0) * np.linalg.norm(residual)
            weights = np.divide(residual @ residualized, norms, out=np.zeros(len(names)), where=norms > 0)
        order = sorted(range(len(names)), key=lambda j: (-abs(weights[j]), j))
        eligible = {names[j] for j in order[:limit] if abs(weights[j]) > TIE}
        return eligible, weights

    def predict(self, recipe):
        # Duplicate Ridge parameters share fits, but all candidate labels are logged.
        name = f"ridge:{GRID[recipe.estimator]['alpha']:g}" if recipe.estimator.startswith('Ridge') else recipe.estimator
        key = (name, recipe.raw, recipe.terms, recipe.transform, recipe.dimension, recipe.members)
        if key not in self.cache:
            if recipe.members:
                pred = np.mean([self.predict(part) for part in recipe.members], axis=0)
            else:
                x, z = self.matrices(recipe)
                if recipe.estimator in XGB:
                    import xgboost as xgb

                    params = XGB[recipe.estimator].copy()
                    rounds = params.pop('rounds')
                    model = xgb.train(params, xgb.DMatrix(x, label=self.y, nthread=1), num_boost_round=rounds)
                    pred = model.predict(xgb.DMatrix(z, nthread=1)).astype(float)
                else:
                    params = GRID[recipe.estimator]
                    model = ElasticNet(**params) if 'l1_ratio' in params else Ridge(**params)
                    pred = model.fit(x, self.y).predict(z)
            if not np.isfinite(pred).all():
                raise ValueError(f'Nonfinite model prediction: {recipe}')
            self.cache[key] = pred
        return self.cache[key]


@dataclass(frozen=True)
class Evaluated:
    recipe: Recipe
    score: float
    strategy: str


class HistoricalSelection:
    """Select a recipe from three independent historical validation pipelines."""

    def __init__(self, folds, outcomes, context):
        self.folds, self.outcomes, self.context = folds, outcomes, context
        self.scores, self.screens, self.choices = [], [], []

    @lru_cache(maxsize=None)
    def fold_scores(self, recipe):
        return tuple(ic(f.predict(recipe), y) for f, y in zip(self.folds, self.outcomes))

    def score(self, recipe, strategy, step=0):
        scores = self.fold_scores(recipe)
        # Constant candidate predictions get zero, preserving the frozen policy.
        # Degenerate realized validation outcomes are rejected in cohort construction.
        mean = float(np.mean(np.nan_to_num(scores, nan=0.)))
        for i, score in enumerate(scores, 1):
            self.scores.append(dict(**self.context, strategy=strategy, step=step, recipe=serial(recipe),
                                    estimator=recipe.estimator, fold=i, rank_ic=0. if np.isnan(score) else score,
                                    degenerate_prediction=bool(np.isnan(score)), mean_rank_ic=mean))
        return Evaluated(recipe, mean, strategy)

    @staticmethod
    def winner(results):
        top = max(r.score for r in results)
        return next(r for r in results if r.score >= top - TIE)

    def choose(self, results, decision):
        best = self.winner(results)
        others = [r for r in results if r is not best]
        second = self.winner(others) if others else None
        self.choices.append(dict(**self.context, decision=decision, winner=best.strategy, recipe=serial(best.recipe),
                                 cv_rank_ic=best.score, runner_up=second.score if second else np.nan,
                                 runner_up_recipe=serial(second.recipe) if second else '',
                                 candidates=len(results), cv_dispersion=float(np.std([r.score for r in results]))))
        return best

    def grid(self, strategy, raw=(), terms=(), transform='raw', dimension=0, algos=GRID, step=0):
        options = [self.score(Recipe(a, raw, terms, transform, dimension), strategy, step) for a in algos]
        return self.choose(options, f'{strategy}:grid:{step}')

    def screened(self, strategy, names, kind, limit):
        passes = []
        for i, fold in enumerate(self.folds, 1):
            eligible, coef = fold.screen(names, kind, limit)
            passes.append(eligible)
            self.screens.extend(dict(**self.context, strategy=strategy, fold=i, kind=kind, feature=field,
                                     screening_score=float(value), passed=field in eligible)
                                for field, value in zip(names, coef))
        return tuple(name for name in names if all(name in f for f in passes))

    def forward(self, strategy, names, base, cap, algos=GRID, transform='raw', interaction=False):
        chosen = ()
        best = base
        for step in range(1, cap + 1):
            options = []
            for name in names:
                if name in chosen:
                    continue
                fields = (*chosen, name)
                parents = tuple(dict.fromkeys(f.split(' × ')[0] for f in fields)) if interaction else fields
                options.append((fields, self.grid(strategy, parents, fields if interaction else (),
                                                  transform=transform, algos=algos, step=step)))
            if not options:
                break
            winner = self.choose([candidate for _, candidate in options], f'{strategy}:forward:{step}')
            if winner.score <= best.score + GAIN + TIE:
                break
            chosen = next(fields for fields, item in options if item is winner)
            best = winner
        return Evaluated(best.recipe, best.score, strategy)

    def ensemble(self, strategy, constituents):
        recipe = Recipe(estimator='Ensemble', members=tuple(r.recipe for r in constituents))
        return self.score(recipe, strategy)

    def family(self, prefix, block, baseline, pca=False):
        single = [self.grid(f'{prefix}.single', (name,)) for name in block]
        qualified = [item for item in single if item.score > baseline.score + GAIN + TIE]
        qualified.sort(key=lambda item: -round(item.score, 12))
        standard = [self.forward(f'{prefix}.forward', block, baseline, len(block)),
                    self.ensemble(f'{prefix}.ensemble', qualified[:4]) if qualified
                    else Evaluated(baseline.recipe, baseline.score, f'{prefix}.ensemble')]
        if pca:
            standard.append(self.choose([self.grid(f'{prefix}.pca', block, transform='pca', dimension=k)
                                         for k in (2, 4, 6)], f'{prefix}.pca:dimensions'))
        picked = self.choose(standard, prefix)
        if picked.score <= baseline.score + GAIN + TIE:
            picked = Evaluated(baseline.recipe, baseline.score, f'{prefix}.controls_fallback')
        full = self.grid(f'{prefix}*.all', block)
        prefix2 = f'{prefix} v2'
        terms = self.screened(f'{prefix2}.interactions', interaction_names(block), 'interaction', 16)
        screened = self.screened(f'{prefix2}.screened', block, 'marginal', min(7, len(block)))
        alternate = [self.forward(f'{prefix2}.interactions', terms, baseline, 4, interaction=True),
                     self.forward(f'{prefix2}.residual', block, baseline, 4, transform='residual'),
                     self.forward(f'{prefix2}.screened', screened, baseline, 4)]
        xgb_base = self.grid(f'{prefix2}.xgb_controls', algos=XGB)
        xgb = self.forward(f'{prefix2}.xgb', block, xgb_base, 2, algos=XGB)
        alternate.append(xgb if xgb.recipe.raw else Evaluated(baseline.recipe, baseline.score, xgb.strategy))
        good = [r for r in alternate if r.score > picked.score + GAIN + TIE and r.recipe != picked.recipe]
        distinct = list({r.recipe: r for r in reversed(good)}.values())[::-1]
        meta = self.ensemble(f'{prefix2}.meta', distinct) if len(distinct) >= 2 else None
        v2 = self.choose([*alternate, *([meta] if meta else [])], prefix2)
        if v2.score <= picked.score + GAIN + TIE:
            v2 = Evaluated(picked.recipe, picked.score, f'{prefix2}.standard_fallback')
        self.choices.append(dict(**self.context, decision=f'{prefix2}.meta:eligibility', winner='eligible' if meta else 'ineligible',
                                 candidates=len(distinct), recipe=serial(meta.recipe) if meta else ''))
        extra = {r.strategy: r for r in [*standard, *alternate, *([meta] if meta else [])]}
        return {prefix: picked, f'{prefix}*': full, prefix2: v2, **extra}

    def run(self, lm, fb):
        baseline = self.grid('A.controls')
        b, c = self.family('B', lm, baseline, pca=True), self.family('C', fb, baseline)
        joint = (*lm, *fb)
        d1 = self.forward('D1.joint_raw', joint, baseline, 8)
        names = self.screened('D2.joint_interactions', interaction_names(joint), 'interaction', 26)
        d2 = self.forward('D2.joint_interactions', names, baseline, 4, interaction=True)
        d3 = self.ensemble('D3.equal_weight', [b['B'], c['C']])
        self.fold_scores.cache_clear()
        return {'A': baseline, **b, **c, 'D1': d1, 'D2': d2, 'D3': d3}
