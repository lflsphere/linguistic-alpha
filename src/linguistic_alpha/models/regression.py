"""Window fits for Models A / B / C / C_alone: OLS, lasso, ridge and elastic net.

Every estimator runs on the same transformed inputs, built from the training window only:
  * Missing regressors: the training median (``fill_zero`` columns: 0); the target is winsorised
    at the training window's own cutoffs (test targets are never touched).
  * Fixed effects by demeaning (``models.fe_method: demean``): target and regressors are demeaned
    by industry and by quarter, alternating until stable (the panel is unbalanced), so no
    estimator ever shrinks a dummy. Test rows subtract the training industry effects and the
    average training quarter effect; the test quarter's own effect is unknown and drops out of
    the prediction (a uniform shift within the quarter, so it does not move a rank IC). An
    industry absent from training gets the average industry effect. Two predictions per row:
    ``pred`` carries one level for every row (the average industry + quarter effect of the
    target: fixed effects as nuisance terms), ``pred_ind`` adds the target's own training
    industry effect (``Fitted.industry_offset``).
  * Only language is penalised (``models.unpenalized``): Model A's regressors are partialled out
    (Frisch-Waugh). The target and the language columns are residualised on them, the
    language columns are scaled to unit SD, and the penalised fit runs on those residuals. For
    squared loss this is exact; the control coefficients are then OLS of
    (target - language fit) on the controls: beta_A = g_y - G beta_L. So Model A is plain OLS
    under every estimator, and OLS is the zero-penalty member of each path.
  * Penalties (lasso / ridge / enet): chosen by validation MSE over ``splits.inner_cv`` folds
    (time-ordered, embargoed), each fold rebuilding every step above from its own training
    rows, then refitted on the whole window. Never chosen on the test block.
  * ``tone_resid`` (and ``finbert_tone_resid``): whole-call tone regressed on the release
    metrics inside the training window, applied to the test rows (``add_resid_terms``).

``fama_macbeth`` and ``pooled_ols`` (in-sample inference with clustered SEs, Newey-West slopes,
BH-FDR across language) are exploratory and not built yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from linguistic_alpha.models.specs import ModelSpec

PENALISED = ("lasso", "ridge", "enet")


# ----------------------------------------------------------------------------- preprocessing
@dataclass
class Prep:
    """Fill values, target cutoffs and fixed effects, fitted on one set of training rows."""
    cols: list[str]
    target: str
    fill: pd.Series = field(default=None)
    cut: tuple[float, float] = (np.nan, np.nan)
    ind_fx: pd.DataFrame = field(default=None)    # industry x column effects
    ind_mean: pd.Series = field(default=None)     # average industry effect (unseen industries)
    q_mean: pd.Series = field(default=None)       # average quarter effect

    @classmethod
    def fit(cls, df: pd.DataFrame, cols: list[str], target: str, industry: str,
            fill_zero=(), winsor=(0.01, 0.99), iters: int = 200, tol: float = 1e-10
            ) -> tuple["Prep", pd.DataFrame]:
        p = cls(list(cols), target)
        x = df[cols].astype(float)
        p.fill = x.median().fillna(0.0)
        for c in fill_zero:
            if c in p.fill:
                p.fill[c] = 0.0
        x = x.fillna(p.fill)
        lo, hi = df[target].quantile(list(winsor))
        p.cut = (lo, hi)
        x[target] = df[target].clip(lo, hi)
        ind = df[industry].astype(str).to_numpy()
        q = df["quarter"].astype(str).to_numpy()
        b = np.zeros(x.shape)
        prev = None
        for _ in range(iters):
            a_g = (x - b).groupby(ind).mean()
            a = a_g.loc[ind].to_numpy()
            b_g = (x - a).groupby(q).mean()
            b = b_g.loc[q].to_numpy()
            r = x.to_numpy() - a - b
            if prev is not None and np.abs(r - prev).max() < tol:
                break
            prev = r
        p.ind_fx = a_g
        p.ind_mean = pd.Series(a.mean(0), index=x.columns)
        p.q_mean = pd.Series(b.mean(0), index=x.columns)
        return p, pd.DataFrame(r, index=df.index, columns=x.columns)

    def level(self, df: pd.DataFrame, industry: str) -> pd.DataFrame:
        """Industry effect + average quarter effect for each row (unseen industry: average)."""
        ind = df[industry].astype(str)
        fx = self.ind_fx.reindex(ind.to_numpy())
        fx = fx.fillna(self.ind_mean)
        return fx.add(self.q_mean, axis=1).set_axis(df.index)

    def apply(self, df: pd.DataFrame, industry: str) -> pd.DataFrame:
        """Demeaned regressors for new rows (the target column is not needed)."""
        x = df[self.cols].astype(float).fillna(self.fill[self.cols])
        return x - self.level(df, industry)[self.cols]


# ----------------------------------------------------------------------------- paths
def ridge_path(Z: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Coefficients (k x n_alphas) minimising ||y - Zb||^2 + alpha ||b||^2."""
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    uy = U.T @ y
    return np.stack([Vt.T @ (s / (s ** 2 + a) * uy) for a in alphas], axis=1)


def enet_path(Z: np.ndarray, y: np.ndarray, alphas: np.ndarray, l1_ratio: float) -> np.ndarray:
    """Coefficients (k x n_alphas), sklearn's objective 1/(2n)||y - Zb||^2 + a*l1||b||_1 +
    a*(1-l1)/2 ||b||^2 (no intercept: inputs are demeaned)."""
    from sklearn.linear_model import enet_path as _path

    order = np.argsort(alphas)[::-1]
    _, coefs, _ = _path(Z, y, l1_ratio=l1_ratio, alphas=alphas[order], max_iter=20000, tol=1e-6)
    out = np.empty_like(coefs)
    out[:, order] = coefs
    return out


def alpha_grid(estimator: str, Z: np.ndarray, y: np.ndarray, l1_ratio: float, n: int
               ) -> np.ndarray:
    if estimator == "ridge":
        return len(y) * np.logspace(2, -4, n)     # Z has unit SD: alpha / n is the shrink ratio
    a_max = np.abs(Z.T @ y).max() / (len(y) * l1_ratio)   # smallest penalty that zeroes all
    return a_max * np.logspace(0, -4, n)


# ----------------------------------------------------------------------------- one fit
@dataclass
class Fitted:
    a_cols: list[str]
    l_cols: list[str]
    prep: Prep
    industry: str
    g_y: np.ndarray            # y on Model A
    G: np.ndarray              # language on Model A (k_A x k_L)
    sd: np.ndarray             # SD of residualised language
    Z: np.ndarray
    ry: np.ndarray

    def path_coefs(self, estimator: str, alphas: np.ndarray, l1: float) -> np.ndarray:
        """beta_L on the original language scale, k_L x n_alphas."""
        if not self.l_cols:
            return np.zeros((0, len(alphas)))
        if estimator == "ols":
            b = np.linalg.lstsq(self.Z, self.ry, rcond=None)[0][:, None]
        elif estimator == "ridge":
            b = ridge_path(self.Z, self.ry, alphas)
        else:
            b = enet_path(self.Z, self.ry, alphas, l1)
        return b / self.sd[:, None]

    def predict(self, df: pd.DataFrame, beta_l: np.ndarray) -> np.ndarray:
        """Predictions (n x n_alphas) for new rows: y level + X_A g_y + (X_L - X_A G) beta_L."""
        x = self.prep.apply(df, self.industry)
        xa = _with_const(x[self.a_cols].to_numpy())
        t = self.prep.target                # one level for every row: average industry + quarter
        base = xa @ self.g_y + self.prep.ind_mean[t] + self.prep.q_mean[t]
        if not self.l_cols:
            return base[:, None]
        rl = x[self.l_cols].to_numpy() - xa @ self.G
        return base[:, None] + rl @ beta_l

    def industry_offset(self, df: pd.DataFrame) -> np.ndarray:
        """The target's training industry effect minus the average one, per row (0 for an
        industry not seen in training): add it to ``predict`` for the industry-level variant."""
        t = self.prep.target
        return (self.prep.level(df, self.industry)[t].to_numpy()
                - self.prep.ind_mean[t] - self.prep.q_mean[t])

    def coefficients(self, beta_l: np.ndarray) -> pd.Series:
        beta_a = self.g_y - self.G @ beta_l if self.l_cols else self.g_y
        return pd.Series(np.concatenate([beta_a, beta_l]),
                         index=["const"] + self.a_cols + self.l_cols)


def _with_const(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x])


def prepare(train: pd.DataFrame, a_cols: list[str], l_cols: list[str], target: str,
            industry: str, fill_zero=(), winsor=(0.01, 0.99)) -> Fitted:
    prep, d = Prep.fit(train, a_cols + l_cols, target, industry, fill_zero, winsor)
    xa = _with_const(d[a_cols].to_numpy())
    y = d[target].to_numpy()
    g_y = np.linalg.lstsq(xa, y, rcond=None)[0]
    ry = y - xa @ g_y
    if l_cols:
        xl = d[l_cols].to_numpy()
        G = np.linalg.lstsq(xa, xl, rcond=None)[0]
        rl = xl - xa @ G
        sd = rl.std(axis=0)
        sd[sd == 0] = 1.0
        Z = rl / sd
    else:
        G, sd, Z = np.zeros((xa.shape[1], 0)), np.zeros(0), np.zeros((len(y), 0))
    return Fitted(a_cols, l_cols, prep, industry, g_y, G, sd, Z, ry)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, spec: ModelSpec, a_cols: list[str],
                estimator: str, cfg: dict, folds: list[tuple[pd.Index, pd.Index]] = (),
                with_industry_level: bool = False):
    """Test predictions, coefficients and tuning info for one model in one window; with
    ``with_industry_level`` also the target's industry offset for the test rows (prediction
    with the industry level = prediction + offset; penalties are chosen on the common level).

    ``spec.regressors`` minus ``a_cols`` is the language block (penalised); ``a_cols`` are
    never penalised. ``folds`` are inner-CV (train, validation) index pairs of ``train``."""
    r = cfg["models"].get("run", {})
    industry = r.get("industry", "gsector")
    fill_zero = r.get("fill_zero", ())
    winsor = tuple(r.get("target_winsor", (0.01, 0.99)))
    n_alphas = int(r.get("n_alphas", 30))
    l1_grid = {"lasso": [1.0], "enet": list(r.get("enet_l1_ratios", [0.1, 0.5, 0.9])),
               "ridge": [0.0], "ols": [0.0]}[estimator]
    l_cols = [c for c in spec.regressors if c not in a_cols]
    target = spec.target
    full = prepare(train, a_cols, l_cols, target, industry, fill_zero, winsor)
    extra = (full.industry_offset(test),) if with_industry_level else ()
    info: dict = {"n_train": len(train), "n_language": len(l_cols)}

    if estimator == "ols" or not l_cols:
        beta = full.path_coefs("ols", np.zeros(1), 0.0)[:, 0]
        info.update(alpha=0.0, l1_ratio=np.nan)
        return (full.predict(test, beta[:, None])[:, 0], full.coefficients(beta), info) + extra

    grids = {l1: alpha_grid(estimator, full.Z, full.ry, l1 or 1.0, n_alphas) for l1 in l1_grid}
    mse = {l1: np.zeros(n_alphas) for l1 in l1_grid}
    n_val = 0
    for tr, va in folds:
        f = prepare(train.loc[tr], a_cols, l_cols, target, industry, fill_zero, winsor)
        y_va = train.loc[va, target].clip(*f.prep.cut).to_numpy()
        for l1 in l1_grid:
            pred = f.predict(train.loc[va], f.path_coefs(estimator, grids[l1], l1))
            mse[l1] += ((pred - y_va[:, None]) ** 2).sum(axis=0)
        n_val += len(va)
    if n_val:
        l1, i = min(((l1, int(np.argmin(m))) for l1, m in mse.items()),
                    key=lambda t: mse[t[0]][t[1]])
    else:                                   # no validation fold: least penalised end of the path
        l1, i = l1_grid[0], n_alphas - 1
    alpha = grids[l1][i]
    beta = full.path_coefs(estimator, np.array([alpha]), l1)[:, 0]
    info.update(alpha=float(alpha), l1_ratio=float(l1) if estimator != "ridge" else np.nan,
                alpha_index=i, n_alphas=n_alphas, val_mse=float(mse[l1][i] / max(n_val, 1)),
                n_nonzero=int((np.abs(beta) > 0).sum()))
    return (full.predict(test, beta[:, None])[:, 0], full.coefficients(beta), info) + extra


def add_resid_terms(train: pd.DataFrame, test: pd.DataFrame, release: list[str]
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``tone_resid`` (whole-call tone) and ``finbert_tone_resid`` (mean of the FinBERT section
    tones) regressed on the release metrics in the training window, applied to both."""
    train, test = train.copy(), test.copy()
    sources = {"tone_resid": lambda d: d["tone_call"] if "tone_call" in d else None,
               "finbert_tone_resid": lambda d: (
                   d[["finbert_tone_prepared", "finbert_tone_answers"]].mean(axis=1)
                   if {"finbert_tone_prepared", "finbert_tone_answers"} <= set(d.columns)
                   else None)}
    for name, src in sources.items():
        y_tr, y_te = src(train), src(test)
        if y_tr is None:
            continue
        x_tr = train[release].astype(float)
        fill = x_tr.median().fillna(0.0)
        X = _with_const(x_tr.fillna(fill).to_numpy())
        ok = y_tr.notna().to_numpy()
        b = np.linalg.lstsq(X[ok], y_tr.to_numpy()[ok], rcond=None)[0]
        train[name] = y_tr - X @ b
        test[name] = y_te - _with_const(test[release].astype(float).fillna(fill).to_numpy()) @ b
    return train, test


def fama_macbeth(panel: pd.DataFrame, spec: ModelSpec, period: str = "quarter") -> pd.DataFrame:
    raise NotImplementedError


def pooled_ols(panel: pd.DataFrame, spec: ModelSpec, cluster: tuple[str, ...] = ("permno",)
               ) -> pd.DataFrame:
    raise NotImplementedError
