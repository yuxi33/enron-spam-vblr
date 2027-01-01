"""补充实验：比较不同训练规模下 LR 与 VBLR 的测试表现。"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from corpus import load_corpus, split_indices
from main import N_FEATURES, RESULTS, SEED, evaluate, save_rows
from vblr import VariationalLogisticRegression


def run():
    texts, y, _ = load_corpus()
    train, valid, test = split_indices(y, SEED)
    RESULTS.mkdir(exist_ok=True)
    rows, summary = [], []
    for n in (100, 500, 1000):
        for seed in (101, 102, 103):
            idx, _ = train_test_split(train, train_size=n, stratify=y[train],
                                      random_state=seed)
            # 词表和 IDF 都限于本次抽取的邮件，两种模型共享特征。
            vec = TfidfVectorizer(lowercase=False, tokenizer=str.split, token_pattern=None,
                                  min_df=5, max_df=0.95, max_features=N_FEATURES,
                                  sublinear_tf=True, norm="l2")
            x = vec.fit_transform(texts[idx])
            x_val = vec.transform(texts[valid])
            candidates = [LogisticRegression(C=c, max_iter=1000, tol=1e-7).fit(x, y[idx])
                          for c in (0.1, 1, 10, 100)]
            lr = min(candidates, key=lambda m: log_loss(y[valid], m.predict_proba(x_val)))
            vb = VariationalLogisticRegression().fit(x, y[idx])
            if not vb.converged_:
                raise RuntimeError(f"VBLR 未收敛，n={n}, seed={seed}")
            x_test = vec.transform(texts[test])
            for name, model in (("LR", lr), ("VBLR", vb)):
                scores = evaluate(y[test], model.predict_proba(x_test)[:, 1])
                rows.append(dict(n=n, seed=seed, features=x.shape[1], model=name,
                                 lr_c=lr.C, vb_steps=vb.n_iter_, **scores))
            print(n, seed, x.shape[1], lr.C, vb.n_iter_, flush=True)
        for name in ("LR", "VBLR"):
            group = [r for r in rows if r["n"] == n and r["model"] == name]
            result = dict(n=n, model=name, repeats=len(group))
            for key in ("accuracy", "f1", "brier"):
                values = [r[key] for r in group]
                result[key + "_mean"] = np.mean(values)
                result[key + "_sd"] = np.std(values, ddof=1)
            summary.append(result)
    save_rows("learning_curve_runs.csv", rows)
    save_rows("learning_curve.csv", summary)


if __name__ == "__main__":
    with threadpool_limits(limits=3, user_api="blas"):
        run()
