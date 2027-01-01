"""数值与数据划分检查，运行 python -m unittest -v。"""

import unittest

import numpy as np
from scipy import sparse
from scipy.special import expit

from corpus import normalize, split_indices
from vblr import VariationalLogisticRegression, quadratic_diag


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(300, 6))
        self.y = rng.binomial(1, expit(2 * self.x[:, 0]))

    def test_quadratic_form(self):
        cov = self.x.T @ self.x
        actual = quadratic_diag(sparse.csr_matrix(self.x), cov, batch_size=31)
        expected = np.diag(self.x @ cov @ self.x.T)
        np.testing.assert_allclose(actual, expected)

    def test_first_update(self):
        """在小矩阵上独立计算第一次高斯更新与精度期望。"""
        model = VariationalLogisticRegression(max_iter=1).fit(self.x, self.y)
        x = np.column_stack((np.ones(len(self.x)), self.x))
        precision = np.diag([0.01] + [0.1] * 6) + np.tanh(0.5) / 2 * x.T @ x
        mean = np.linalg.solve(precision, x.T @ (self.y - 0.5))
        np.testing.assert_allclose(precision @ model.cov_, np.eye(7), atol=1e-12)
        np.testing.assert_allclose(mean, model.mean_)
        moment = np.sum(mean[1:] ** 2) + np.trace(model.cov_[1:, 1:])
        self.assertAlmostEqual(model.alpha_, 4 / (10 + moment / 2))

    def test_inference(self):
        for fixed in (None, 0.1):
            model = VariationalLogisticRegression(fixed_alpha=fixed).fit(self.x, self.y)
            self.assertTrue(model.converged_)
            bounds = [r["bound"] for r in model.history_]
            self.assertTrue(np.all(np.diff(bounds) >= -1e-9))
            np.linalg.cholesky(model.cov_)
            self.assertAlmostEqual(model.coef_[0, 0], 2, delta=0.4)
            p = model.predict_proba(sparse.csr_matrix(self.x))
            q = model.predict_proba(self.x, integrate=False)
            np.testing.assert_allclose(p.sum(axis=1), 1)
            np.testing.assert_array_equal(p[:, 1] >= 0.5, q[:, 1] >= 0.5)
            self.assertTrue(np.all(np.abs(p - 0.5) <= np.abs(q - 0.5) + 1e-12))

    def test_acceleration(self):
        """对同一组模拟数据比较加速法和普通坐标上升的收敛解。"""
        for fixed in (None, 0.1):
            a = VariationalLogisticRegression(fixed_alpha=fixed, tol=1e-11)
            b = VariationalLogisticRegression(fixed_alpha=fixed, tol=1e-11, memory=0)
            a.fit(self.x, self.y)
            b.fit(self.x, self.y)
            self.assertTrue(a.converged_ and b.converged_)
            np.testing.assert_allclose(a.mean_, b.mean_, atol=2e-5)
            np.testing.assert_allclose(a.cov_, b.cov_, atol=2e-5)

    def test_data(self):
        self.assertEqual(normalize(b"Subject: WIN $100!"), normalize(b"win $20"))
        parts = split_indices(self.y, 42)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(self.y)))


if __name__ == "__main__":
    unittest.main()
