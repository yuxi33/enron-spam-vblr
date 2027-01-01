"""带高斯先验的二分类 Logistic 回归，采用 Jaakkola–Jordan 下界。"""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, gammaln
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def add_intercept(x):
    """第 0 列为截距，其先验精度独立于词项系数。"""
    return sparse.hstack([np.ones((x.shape[0], 1)), sparse.csr_matrix(x)],
                         format="csr")


def quadratic_diag(x, cov, batch_size=1024):
    """分块求 diag(X S Xᵀ)，避免构造 n × n 矩阵。"""
    out = np.empty(x.shape[0])
    for start in range(0, len(out), batch_size):
        block = x[start:start + batch_size]
        prod = block.multiply(block @ cov)
        out[start:start + block.shape[0]] = np.asarray(prod.sum(axis=1)).ravel()
    return np.maximum(out, 0.0)


def anderson_candidate(states, residuals):
    """最小二乘组合最近的固定点残差，外推下一轮 (ξ, log α)。"""
    diff = np.diff(np.asarray(residuals), axis=0).T
    coeff = np.linalg.lstsq(diff, residuals[-1], rcond=1e-9)[0]
    trial = states[-1] - np.diff(np.asarray(states), axis=0).T @ coeff
    if np.any(trial[:-1] < 0) or abs(trial[-1]) > 25:
        return states[-1]
    return trial


class VariationalLogisticRegression(ClassifierMixin, BaseEstimator):
    """分组平均场 q(β)q(α)，保留 β 的完整协方差。

    α 采用 Gamma(shape, rate) 先验。给定 fixed_alpha 时取消该层，
    用于固定先验精度的消融实验。输入不包含截距列。
    """

    def __init__(self, shape=1.0, rate=10.0, fixed_alpha=None,
                 intercept_precision=0.01, max_iter=500, tol=1e-6, memory=5):
        self.shape = shape
        self.rate = rate
        self.fixed_alpha = fixed_alpha
        self.intercept_precision = intercept_precision
        self.max_iter = max_iter
        self.tol = tol
        self.memory = memory

    def _prior_term(self, second_moment):
        """更新 q(α) 并返回词项先验及 α 的负 KL 项，省略高斯常数。"""
        p = self.n_features_in_
        if self.fixed_alpha is not None:
            self.alpha_ = self.fixed_alpha
            return 0.5 * (p * np.log(self.alpha_) - self.alpha_ * second_moment)

        a = self.shape + p / 2
        b = self.rate + second_moment / 2
        self.alpha_ = a / b
        # 代入最优 q(α) 后，含 E[log α] 和 E[α] 的项相消。
        return (self.shape * np.log(self.rate) - gammaln(self.shape)
                + gammaln(a) - a * np.log(b))

    def fit(self, X, y):
        """交替更新高斯后验、先验精度和各样本的局部参数 ξ。"""
        X, y = validate_data(self, X, y, accept_sparse="csr", dtype=np.float64)
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("训练标签应包含 0 和 1 两个类别。")
        tau = self.intercept_precision
        if min(self.shape, self.rate, tau, self.tol) <= 0 or self.max_iter < 1:
            raise ValueError("超参数和最大迭代次数必须为正。")
        self.alpha_ = (self.shape / self.rate if self.fixed_alpha is None
                       else self.fixed_alpha)
        if self.alpha_ <= 0:
            raise ValueError("固定先验精度必须为正。")

        x = add_intercept(X)
        n, d = x.shape
        linear = x.T @ (y - 0.5)
        identity = np.eye(d)
        state = np.r_[np.ones(n), np.log(self.alpha_)]
        states, residuals = [], []
        self.history_ = []
        self.converged_ = False
        previous = None
        while len(self.history_) < self.max_iter:
            step = len(self.history_) + 1
            accelerated = bool(states) and state is not states[-1]
            xi = state[:-1]
            alpha = self.fixed_alpha if self.fixed_alpha is not None else np.exp(state[-1])
            # 权重 2λ(ξ) = tanh(ξ/2)/(2ξ)，在原点的极限为 1/4。
            w = np.divide(np.tanh(xi / 2), 2 * xi,
                          out=np.full(n, 0.25), where=xi > 1e-10)
            precision = (x.T @ x.multiply(w[:, None])).toarray()
            precision.flat[::d + 1] += alpha
            precision[0, 0] += tau - alpha
            factor = cho_factor(precision, lower=True)
            mean = cho_solve(factor, linear)
            cov = cho_solve(factor, identity)
            second = mean ** 2 + cov.diagonal()
            prior = self._prior_term(second[1:].sum())
            xi = np.sqrt((x @ mean) ** 2 + quadratic_diag(x, cov))

            # 更新 ξ 后 E[(xᵀβ)²] = ξ²，局部二次项相消。
            # 记录的是 JJ 进一步下界，包含截距先验和高斯熵。
            likelihood = linear @ mean - np.logaddexp(xi / 2, -xi / 2).sum()
            entropy = d / 2 - np.log(factor[0].diagonal()).sum()
            intercept = 0.5 * (np.log(tau) - tau * second[0])
            bound = likelihood + entropy + intercept + prior
            if not np.isfinite(bound):
                raise FloatingPointError("变分下界出现非有限值。")
            improvement = (np.inf if previous is None else
                           (bound - previous) / max(1.0, abs(previous)))
            if accelerated and improvement < 0:
                # 拒绝降低下界的外推，从上一次合法更新继续普通 CAVI。
                state = states[-1]
                states, residuals = [], []
                continue
            if improvement < -1e-10:
                raise ArithmeticError("变分下界下降，请检查更新公式或数值精度。")
            self.history_.append(dict(iteration=step, bound=bound, alpha=self.alpha_,
                                      accelerated=accelerated))
            # 外推步接近收敛时，必须再由普通更新确认。
            if improvement < self.tol and not accelerated:
                self.converged_ = True
                break
            previous = bound
            updated = np.r_[xi, np.log(self.alpha_)]
            states = (states + [updated])[-(self.memory + 1):]
            residuals = (residuals + [updated - state])[-(self.memory + 1):]
            state = updated
            if len(states) > 1 and improvement >= self.tol:
                state = anderson_candidate(states, residuals)

        self.mean_, self.cov_, self.n_iter_ = mean, cov, step
        self.intercept_ = mean[:1]
        self.coef_ = mean[None, 1:]
        return self

    def predict_proba(self, X, *, integrate=True):
        """用 Logistic-Gaussian 积分近似预测，或仅用均值作消融对照。"""
        check_is_fitted(self, "mean_")
        x = add_intercept(validate_data(self, X, reset=False,
                                        accept_sparse="csr", dtype=np.float64))
        score = x @ self.mean_
        if integrate:
            score /= np.sqrt(1 + np.pi / 8 * quadratic_diag(x, self.cov_))
        prob = expit(score)
        return np.column_stack((1 - prob, prob))

    def predict(self, X):
        """以 0.5 为统一分类阈值。"""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
