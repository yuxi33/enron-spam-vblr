"""复核报告中的文本统计和 LR、VBLR 逐封比较。先运行 main.py。"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from corpus import load_corpus, split_indices
from main import N_FEATURES, RESULTS, SEED


def main():
    texts, y, _ = load_corpus()
    train, _, test = split_indices(y, SEED)
    lengths = np.array([len(t.split()) for t in texts])
    vec = TfidfVectorizer(lowercase=False, tokenizer=str.split, token_pattern=None,
                          min_df=5, max_df=0.95, max_features=N_FEATURES,
                          sublinear_tf=True, norm="l2")
    x = vec.fit_transform(texts[train])
    print("平均非零词项数", x.nnz / len(train))
    for label in (0, 1):
        print("类别", label, "长度四分位数", np.percentile(lengths[y == label], [25, 50, 75]))
        group = x[y[train] == label]
        for word in ("meeting", "money", "enron"):
            count = group[:, [vec.vocabulary_[word]]].nnz
            print(word, count, count / group.shape[0])
    with np.load(RESULTS / "test_predictions.npz") as data:
        np.testing.assert_array_equal(y[test], data["label"])
        lr, vb = data["LR"], data["VBLR"]
        diff = np.abs(lr - vb)
        disagree = (lr >= 0.5) != (vb >= 0.5)
        print("平均绝对差与最大绝对差", diff.mean(), diff.max())
        print("绝对差不超过 0.01 的比例", np.sum(diff <= 0.01), np.mean(diff <= 0.01))
        print("LR 概率在 [0.45, 0.55] 内的邮件数", np.sum(np.abs(lr - 0.5) <= 0.05))
        print("不同判定的邮件（真实类别、LR、VBLR）")
        print(np.column_stack((y[test], lr, vb))[disagree])
        print("共同错判", np.sum(((lr >= 0.5) != y[test]) & ~disagree))
        print("仅后验均值与 LR 的平均绝对差", np.abs(lr - data["Mean"]).mean())


if __name__ == "__main__":
    main()
