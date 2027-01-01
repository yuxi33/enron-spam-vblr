"""在相同划分、词表与分类阈值下比较三种垃圾邮件分类器。"""

import csv
import json
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

from corpus import ROOT, load_corpus, split_indices
from vblr import VariationalLogisticRegression


RESULTS = ROOT / "results"
SEED = 42
N_FEATURES = 1000


def save_rows(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(y, prob):
    """以垃圾邮件为正类。所有模型均以 0.5 为决策阈值。"""
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                auc=roc_auc_score(y, prob), brier=brier_score_loss(y, prob),
                logloss=log_loss(y, prob), tn=tn, fp=fp, fn=fn, tp=tp)


def select_baselines(x_train, y_train, x_val, y_val):
    """按验证集对数损失确定基线超参数，保留验证记录。"""
    grid = {
        "MNB": [MultinomialNB(alpha=a) for a in (0.01, 0.1, 1.0, 10.0)],
        "LR": [LogisticRegression(C=c, max_iter=1000, tol=1e-7)
               for c in (0.1, 1, 10, 100)],
    }
    selected, records = {}, []
    for name, candidates in grid.items():
        losses = []
        for model in candidates:
            model.fit(x_train, y_train)
            prob = model.predict_proba(x_val)[:, 1]
            losses.append(log_loss(y_val, prob))
            records.append(dict(model=name, setting=str(model), logloss=losses[-1]))
        selected[name] = candidates[np.argmin(losses)]
        print(name, selected[name], flush=True)
    save_rows("validation_grid.csv", records)
    return selected


def fit_vb(name, x, y, **kwargs):
    start = time.perf_counter()
    model = VariationalLogisticRegression(**kwargs).fit(x, y)
    save_rows(f"trace_{name}.csv", model.history_)
    print(f"{name}: steps={model.n_iter_}, alpha={model.alpha_:.6g}, "
          f"bound={model.history_[-1]['bound']:.5f}, "
          f"seconds={time.perf_counter() - start:.1f}", flush=True)
    if not model.converged_:
        raise RuntimeError(f"{name} 尚未收敛，请检查迭代记录。")
    return model


def main():
    RESULTS.mkdir(exist_ok=True)
    texts, labels, info = load_corpus()
    train, valid, test = split_indices(labels, SEED)
    info.update(seed=SEED, features=N_FEATURES)
    info["splits"] = {key: np.bincount(labels[idx]).tolist()
                      for key, idx in zip(("train", "valid", "test"), (train, valid, test))}
    print("raw, retained, [ham, spam]:", info["raw"], info["retained"],
          info["splits"], flush=True)
    (RESULTS / "data.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    vectorizer = TfidfVectorizer(lowercase=False, tokenizer=str.split, token_pattern=None,
                                 min_df=5, max_df=0.95, max_features=N_FEATURES,
                                 sublinear_tf=True, norm="l2")
    x_train = vectorizer.fit_transform(texts[train])
    x_val = vectorizer.transform(texts[valid])
    y_train, y_val = labels[train], labels[valid]
    print("train shape, nnz:", x_train.shape, x_train.nnz, flush=True)
    models = select_baselines(x_train, y_train, x_val, y_val)
    models["VBLR"] = fit_vb("VBLR", x_train, y_train)
    # 消融：精度固定为 Gamma(1,10) 先验均值，其他设置保持不变。
    models["Fixed"] = fit_vb("Fixed", x_train, y_train, fixed_alpha=0.1)

    # 冗余实验：仅根据训练集文档频率选出 50 列，复制一次，不再归一化。
    freq = np.asarray((x_train > 0).sum(axis=0)).ravel()
    columns = np.argsort(-freq, kind="stable")[:50]

    def duplicate(x):
        return sparse.hstack((x, x[:, columns]), format="csr")

    x_duplicate = duplicate(x_train)
    for name in ("MNB", "LR"):
        model = models[name]
        models[name + "_dup"] = type(model)(**model.get_params()).fit(x_duplicate, y_train)
    models["VBLR_dup"] = fit_vb("VBLR_dup", x_duplicate, y_train)

    # 全部设置冻结后才使用测试集。每个模型均只在训练集拟合。
    rows = []
    for split, x, y in (("valid", x_val, y_val),
                        ("test", vectorizer.transform(texts[test]), labels[test])):
        probabilities = {"label": y}
        for name, model in models.items():
            features = duplicate(x) if name.endswith("_dup") else x
            probabilities[name] = model.predict_proba(features)[:, 1]
        probabilities["Mean"] = models["VBLR"].predict_proba(x, integrate=False)[:, 1]
        np.testing.assert_array_equal(probabilities["VBLR"] >= 0.5,
                                      probabilities["Mean"] >= 0.5)
        for name, prob in probabilities.items():
            if name == "label":
                continue
            scores = evaluate(y, prob)
            rows.append(dict(split=split, model=name, **scores))
            print(split, name, " ".join(f"{k}={v:.6f}" for k, v in scores.items()))
        np.savez_compressed(RESULTS / f"{split}_predictions.npz", **probabilities)
    save_rows("metrics.csv", rows)
    from figures import plot_results
    plot_results(RESULTS)


if __name__ == "__main__":
    with threadpool_limits(limits=3, user_api="blas"):
        main()
