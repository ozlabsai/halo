"""Fast, deterministic CPU Reference Fitter for Newton-RL (Arm E2, G0-v2).

Fits a linear Ridge trend plus a zero-mean Matérn-5/2 Gaussian Process on the
residuals, seeing ONLY collected observations ``(X_obs, y_obs)`` and declared
domain ``bounds`` (zero template/equation leakage).

Upgrades over G0-v1:
- Bounds-inferred log-domain input pre-warping on multi-decade positive axes.
- Dual linear-y vs log-y branches scored on raw-y MSE via joint hat-matrix LOOCV
  across lengthscale and nugget grids.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import numpy as np

_RIDGE_ALPHA = 1e-2
_SQRT5 = math.sqrt(5.0)
_LOG_Y_RATIO_MIN = 5.0
_LOOCV_LENGTHSCALE_MULTS = (0.25, 0.5, 1.0, 2.0)
_LOOCV_NUGGET_RATIOS = (1e-6, 1e-3, 1e-2)
_SMALL_K_LENGTHSCALE_MULT = 0.6
_SMALL_K_NUGGET_RATIO = 1e-4
_SKILL_EPS = 1e-12


class _BranchFit(NamedTuple):
    use_log_y: bool
    is_constant: bool
    t_mean: float
    t_std: float
    ridge_weights: np.ndarray
    alpha_vec: np.ndarray
    sigma_f2: float
    nugget: float
    lengthscale: float
    loocv_raw: float


def _matern52_unit_from_dist(dist: np.ndarray, ell: float) -> np.ndarray:
    """Evaluate unit-variance Matérn-5/2 correlation matrix from distances."""
    z = (_SQRT5 / ell) * dist
    return (1.0 + z + (z * z) / 3.0) * np.exp(-z)


def _matern52_from_dist(dist: np.ndarray, sigma_f2: float, ell: float) -> np.ndarray:
    """Evaluate Matérn-5/2 covariance matrix from precomputed Euclidean distances."""
    return sigma_f2 * _matern52_unit_from_dist(dist, ell)


def _pairwise_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distance matrix between rows of A and B."""
    diff = A[:, None, :] - B[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _cholesky_with_jitter(
    K_base: np.ndarray,
    nugget: float,
    eye_k: np.ndarray,
) -> np.ndarray:
    """Compute Cholesky factor L of K_base with tiny jitter fallback."""
    jitter = 0.0
    for attempt in range(4):
        K = K_base if attempt == 0 else K_base + jitter * eye_k
        try:
            return np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            jitter = max(nugget, 1e-10) * (10.0 ** (attempt + 1))

    raise np.linalg.LinAlgError("Cholesky decomposition failed after jitter fallback.")


def _branch_is_finite(branch: _BranchFit) -> bool:
    """Return True iff all fitted parameters of a branch are finite."""
    return (
        math.isfinite(branch.t_mean)
        and math.isfinite(branch.t_std)
        and math.isfinite(branch.sigma_f2)
        and math.isfinite(branch.nugget)
        and math.isfinite(branch.lengthscale)
        and bool(np.all(np.isfinite(branch.ridge_weights)))
        and bool(np.all(np.isfinite(branch.alpha_vec)))
    )


def _validate_bounds(bounds: np.ndarray) -> np.ndarray:
    arr = np.asarray(bounds, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        raise ValueError(
            f"bounds must have shape (d, 2) with d >= 1, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("bounds must contain only finite values.")
    if np.any(arr[:, 1] < arr[:, 0]):
        raise ValueError("bounds must satisfy high_j >= low_j for every dimension.")
    return arr


def _validate_points(X: np.ndarray, d: int, name: str) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != d:
        raise ValueError(
            f"{name} must have shape (n, {d}), got {arr.shape}."
        )
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


class ReferenceFitter:
    """Deterministic Linear Ridge + Matérn-5/2 GP surrogate over bounded inputs."""

    def __init__(self) -> None:
        self._fitted: bool = False
        self._is_empty: bool = False
        self._is_constant: bool = False
        self._d: int = 0
        self._lo: np.ndarray = np.empty(0, dtype=np.float64)
        self._log_x_mask: np.ndarray = np.empty(0, dtype=bool)
        self._mid: np.ndarray = np.empty(0, dtype=np.float64)
        self._safe_half_span: np.ndarray = np.empty(0, dtype=np.float64)
        self._zero_span_mask: np.ndarray = np.empty(0, dtype=bool)
        self._t_mean: float = 0.0
        self._t_std: float = 1.0
        self._ridge_weights: np.ndarray = np.empty(0, dtype=np.float64)
        self._X_train_tilde: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._alpha_vec: np.ndarray = np.empty(0, dtype=np.float64)
        self._sigma_f2: float = 0.0
        self._nugget: float = 1e-10
        self.lengthscale_: float | None = None
        self.use_log_y_: bool = False

    def _rescale_X(self, X: np.ndarray) -> np.ndarray:
        """Rescale X into [-1, 1]^d using bounds-inferred log pre-warping on multi-decade positive axes."""
        if np.any(self._log_x_mask):
            X_tr = X.copy()
            mask = self._log_x_mask
            X_tr[:, mask] = np.log(
                np.maximum(X_tr[:, mask], np.maximum(1e-6 * self._lo[mask], 1e-300))
            )
        else:
            X_tr = X

        X_tilde = (X_tr - self._mid) / self._safe_half_span
        if np.any(self._zero_span_mask):
            X_tilde[:, self._zero_span_mask] = 0.0
        return X_tilde

    def _fit_branch(
        self,
        use_log_y: bool,
        y_arr: np.ndarray,
        d: int,
        k: int,
        sqrt_d: float,
        Phi: np.ndarray,
        gram_inv_Phi_T: np.ndarray,
        I_minus_P: np.ndarray,
        dist: np.ndarray,
        eye_k: np.ndarray,
        K_unit_by_mult: dict[float, np.ndarray],
    ) -> _BranchFit:
        """Fit a single target branch (linear-y or log-y) for k >= 2."""
        target = np.log(y_arr) if use_log_y else y_arr
        t_mean = float(np.mean(target))
        t_std_raw = float(np.std(target))

        if t_std_raw == 0.0 or t_std_raw <= 1e-14 * abs(t_mean):
            ell = (
                _SMALL_K_LENGTHSCALE_MULT * sqrt_d
                if k == 2
                else _LOOCV_LENGTHSCALE_MULTS[0] * sqrt_d
            )
            const_y = math.exp(t_mean) if use_log_y else t_mean
            loocv_raw = float(np.mean((y_arr - const_y) ** 2))
            return _BranchFit(
                use_log_y=use_log_y,
                is_constant=True,
                t_mean=t_mean,
                t_std=1.0,
                ridge_weights=np.zeros(d + 1, dtype=np.float64),
                alpha_vec=np.zeros(k, dtype=np.float64),
                sigma_f2=0.0,
                nugget=1e-10,
                lengthscale=ell,
                loocv_raw=loocv_raw,
            )

        t_std = t_std_raw
        t_s = (target - t_mean) / t_std
        w = gram_inv_Phi_T @ t_s
        r = t_s - Phi @ w
        sigma_f2 = max(float(np.mean(r * r)), 1e-12)
        sigma_t2 = 1.0  # t_s has unit variance

        if k == 2:
            ell = _SMALL_K_LENGTHSCALE_MULT * sqrt_d
            nugget = max(_SMALL_K_NUGGET_RATIO * sigma_t2, 1e-10)
            K = _matern52_from_dist(dist, sigma_f2, ell)
            K[np.diag_indices(k)] += nugget
            L = _cholesky_with_jitter(K, nugget, eye_k)
            alpha_vec = np.linalg.solve(L.T, np.linalg.solve(L, r))
            return _BranchFit(
                use_log_y=use_log_y,
                is_constant=False,
                t_mean=t_mean,
                t_std=t_std,
                ridge_weights=w,
                alpha_vec=alpha_vec,
                sigma_f2=sigma_f2,
                nugget=nugget,
                lengthscale=ell,
                loocv_raw=0.0,
            )

        t_min = float(np.min(target))
        t_max = float(np.max(target))
        diag_idx = np.diag_indices(k)

        best_mse = math.inf
        best_ell = _LOOCV_LENGTHSCALE_MULTS[0] * sqrt_d
        best_nugget = max(_LOOCV_NUGGET_RATIOS[0] * sigma_t2, 1e-10)
        best_alpha = np.zeros(k, dtype=np.float64)

        for nug_r in _LOOCV_NUGGET_RATIOS:
            nugget = max(nug_r * sigma_t2, 1e-10)
            for mult in _LOOCV_LENGTHSCALE_MULTS:
                ell = mult * sqrt_d
                K = sigma_f2 * K_unit_by_mult[mult]
                K[diag_idx] += nugget
                L = _cholesky_with_jitter(K, nugget, eye_k)
                M = np.linalg.solve(L.T, np.linalg.solve(L, I_minus_P))
                a_v = M @ t_s
                M_diag = np.maximum(np.diag(M), 1e-12)
                loo_t = target - t_std * (a_v / M_diag)
                if use_log_y:
                    loo_y = np.exp(np.clip(loo_t, t_min - 8.0, t_max + 8.0))
                else:
                    loo_y = loo_t
                loocv_raw = float(np.mean((y_arr - loo_y) ** 2))
                if loocv_raw < best_mse:
                    best_mse = loocv_raw
                    best_ell = ell
                    best_nugget = nugget
                    best_alpha = a_v

        return _BranchFit(
            use_log_y=use_log_y,
            is_constant=False,
            t_mean=t_mean,
            t_std=t_std,
            ridge_weights=w,
            alpha_vec=best_alpha,
            sigma_f2=sigma_f2,
            nugget=best_nugget,
            lengthscale=best_ell,
            loocv_raw=best_mse,
        )

    def fit(
        self,
        X_obs: np.ndarray,
        y_obs: np.ndarray,
        bounds: np.ndarray,
    ) -> ReferenceFitter:
        """Fit Ridge trend + zero-mean Matérn-5/2 GP to collected observations."""
        bounds_arr = _validate_bounds(bounds)
        d = bounds_arr.shape[0]
        X_arr = _validate_points(X_obs, d, "X_obs")
        y_arr = np.asarray(y_obs, dtype=np.float64)
        k = X_arr.shape[0]
        if y_arr.ndim != 1 or y_arr.shape[0] != k:
            raise ValueError(
                f"y_obs must have shape ({k},), got {y_arr.shape}."
            )
        if k > 0 and not np.all(np.isfinite(y_arr)):
            raise ValueError("y_obs must contain only finite values.")

        self._d = d
        low = bounds_arr[:, 0]
        high = bounds_arr[:, 1]
        self._lo = low
        self._log_x_mask = (low > 0.0) & ((high / np.maximum(low, 1e-300)) >= 10.0)
        tr_low = np.where(self._log_x_mask, np.log(np.maximum(low, 1e-300)), low)
        tr_high = np.where(self._log_x_mask, np.log(np.maximum(high, 1e-300)), high)
        self._mid = 0.5 * (tr_low + tr_high)
        half_span = 0.5 * (tr_high - tr_low)
        self._zero_span_mask = half_span <= 0.0
        self._safe_half_span = np.where(self._zero_span_mask, 1.0, half_span)
        self._fitted = True

        if k == 0:
            self._is_empty = True
            self._is_constant = False
            self._t_mean = 0.0
            self._t_std = 1.0
            self._ridge_weights = np.zeros(d + 1, dtype=np.float64)
            self._X_train_tilde = np.empty((0, d), dtype=np.float64)
            self._alpha_vec = np.empty(0, dtype=np.float64)
            self._sigma_f2 = 0.0
            self._nugget = 1e-10
            self.lengthscale_ = None
            self.use_log_y_ = False
            return self

        self._is_empty = False
        sqrt_d = math.sqrt(d)
        X_tilde = self._rescale_X(X_arr)
        self._X_train_tilde = X_tilde

        if k == 1:
            self._is_constant = True
            self._t_mean = float(y_arr[0])
            self._t_std = 1.0
            self._ridge_weights = np.zeros(d + 1, dtype=np.float64)
            self._alpha_vec = np.zeros(1, dtype=np.float64)
            self._sigma_f2 = 0.0
            self._nugget = 1e-10
            self.lengthscale_ = _SMALL_K_LENGTHSCALE_MULT * sqrt_d
            self.use_log_y_ = False
            return self

        # Shared design, projection, and distance matrices across branches
        Phi = np.empty((k, d + 1), dtype=np.float64)
        Phi[:, 0] = 1.0
        Phi[:, 1:] = X_tilde
        gram = Phi.T @ Phi
        gram[np.diag_indices(d + 1)] += _RIDGE_ALPHA
        gram_inv_Phi_T = np.linalg.solve(gram, Phi.T)
        eye_k = np.eye(k, dtype=np.float64)
        I_minus_P = eye_k - Phi @ gram_inv_Phi_T
        dist = _pairwise_dist(X_tilde, X_tilde)

        K_unit_by_mult: dict[float, np.ndarray] = {}
        if k >= 3:
            for mult in _LOOCV_LENGTHSCALE_MULTS:
                K_unit_by_mult[mult] = _matern52_unit_from_dist(dist, mult * sqrt_d)

        lin_fit = self._fit_branch(
            use_log_y=False,
            y_arr=y_arr,
            d=d,
            k=k,
            sqrt_d=sqrt_d,
            Phi=Phi,
            gram_inv_Phi_T=gram_inv_Phi_T,
            I_minus_P=I_minus_P,
            dist=dist,
            eye_k=eye_k,
            K_unit_by_mult=K_unit_by_mult,
        )

        log_y_eligible = bool(
            np.all(y_arr > 0.0) and (np.max(y_arr) / np.min(y_arr)) >= _LOG_Y_RATIO_MIN
        )
        chosen = lin_fit
        if log_y_eligible:
            log_fit = self._fit_branch(
                use_log_y=True,
                y_arr=y_arr,
                d=d,
                k=k,
                sqrt_d=sqrt_d,
                Phi=Phi,
                gram_inv_Phi_T=gram_inv_Phi_T,
                I_minus_P=I_minus_P,
                dist=dist,
                eye_k=eye_k,
                K_unit_by_mult=K_unit_by_mult,
            )
            if _branch_is_finite(log_fit):
                if k == 2 or (
                    math.isfinite(log_fit.loocv_raw)
                    and log_fit.loocv_raw <= lin_fit.loocv_raw
                ):
                    chosen = log_fit

        self.use_log_y_ = chosen.use_log_y
        self._is_constant = chosen.is_constant
        self._t_mean = chosen.t_mean
        self._t_std = chosen.t_std
        self._ridge_weights = chosen.ridge_weights
        self._alpha_vec = chosen.alpha_vec
        self._sigma_f2 = chosen.sigma_f2
        self._nugget = chosen.nugget
        self.lengthscale_ = chosen.lengthscale
        return self

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        """Predict target values at query inputs using the fitted surrogate."""
        if not self._fitted:
            raise RuntimeError("ReferenceFitter must be fitted before calling predict().")

        X_q = _validate_points(X_query, self._d, "X_query")
        m = X_q.shape[0]
        if m == 0:
            return np.empty(0, dtype=np.float64)
        if self._is_empty:
            return np.zeros(m, dtype=np.float64)
        if self._is_constant:
            val = math.exp(self._t_mean) if self.use_log_y_ else self._t_mean
            return np.full(m, val, dtype=np.float64)

        assert self.lengthscale_ is not None
        X_q_tilde = self._rescale_X(X_q)
        y_ridge = self._ridge_weights[0] + X_q_tilde @ self._ridge_weights[1:]
        dist_q = _pairwise_dist(X_q_tilde, self._X_train_tilde)
        K_star = _matern52_from_dist(dist_q, self._sigma_f2, self.lengthscale_)
        y_gp = K_star @ self._alpha_vec
        t_hat = self._t_mean + self._t_std * (y_ridge + y_gp)
        if self.use_log_y_:
            t_hat = np.clip(
                t_hat,
                max(-700.0, self._t_mean - 30.0),
                min(700.0, self._t_mean + 30.0),
            )
            return np.exp(t_hat)
        return t_hat


def _predictive_skill(
    y_pred: np.ndarray,
    verif_y: np.ndarray,
    mse_null: float,
    objective: Literal["r0", "r2"],
) -> float:
    mse_model = float(np.mean((y_pred - verif_y) ** 2))
    nmse = mse_model / (mse_null + _SKILL_EPS)
    if objective == "r0":
        return float(np.clip(1.0 - nmse, 0.0, 1.0))
    if objective == "r2":
        return float((1.0 + nmse) ** (-2.0))
    raise ValueError(f"Unknown objective: {objective!r}. Expected 'r0' or 'r2'.")


def compute_intermediate_skills(
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    bounds: np.ndarray,
    verif_X: np.ndarray,
    verif_y: np.ndarray,
    objective: Literal["r0", "r2"] = "r0",
) -> list[float]:
    """Compute [s_1, ..., s_B] where s_k is Predictive Skill after k observations."""
    if objective not in ("r0", "r2"):
        raise ValueError(f"Unknown objective: {objective!r}. Expected 'r0' or 'r2'.")

    bounds_arr = _validate_bounds(bounds)
    d = bounds_arr.shape[0]
    X_arr = _validate_points(X_seq, d, "X_seq")
    y_arr = np.asarray(y_seq, dtype=np.float64)
    B = X_arr.shape[0]
    if y_arr.ndim != 1 or y_arr.shape[0] != B:
        raise ValueError(f"y_seq must have shape ({B},), got {y_arr.shape}.")

    verif_X_arr = _validate_points(verif_X, d, "verif_X")
    verif_y_arr = np.asarray(verif_y, dtype=np.float64)
    if verif_y_arr.ndim != 1 or verif_y_arr.shape[0] != verif_X_arr.shape[0]:
        raise ValueError(
            f"verif_y must have shape ({verif_X_arr.shape[0]},), got {verif_y_arr.shape}."
        )
    if verif_X_arr.shape[0] == 0:
        raise ValueError("verif_X and verif_y must be non-empty.")

    if B == 0:
        return []

    mse_null = float(np.var(verif_y_arr))
    fitter = ReferenceFitter()
    skills: list[float] = []
    for k in range(1, B + 1):
        y_pred = fitter.fit(X_arr[:k], y_arr[:k], bounds_arr).predict(verif_X_arr)
        skills.append(_predictive_skill(y_pred, verif_y_arr, mse_null, objective))
    return skills
