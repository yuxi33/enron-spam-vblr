"""直接从 AUEB 预处理压缩包读取邮件，不解压或执行附件。"""

import gzip
import hashlib
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw"
TOKEN = re.compile(r"[a-z]{2,}|\d+|@|\$|€|£")
MARKERS = {"@": "atmarker", "$": "moneytoken", "€": "moneytoken", "£": "moneytoken"}


def normalize(content: bytes) -> str:
    """保留主题与正文，去掉固定字段名，统一数字、货币和邮箱标记。"""
    text = content.decode("latin-1").lower()
    text = re.sub(r"^\s*subject\s*:", "", text)
    tokens = TOKEN.findall(text)
    return " ".join("numtoken" if word.isdigit() else MARKERS.get(word, word)
                    for word in tokens)


def load_corpus():
    """按规范化文本全局去重，若同一文本标签冲突，剔除整组。"""
    records, archives = {}, {}
    for i in range(1, 7):
        path = DATA / f"enron{i}.tar.gz"
        # 读取至 gzip 尾部，确保通过 CRC 检查。
        with gzip.open(path, "rb") as stream:
            while stream.read(1024 * 1024):
                pass
        counts = Counter()
        with tarfile.open(path, "r:gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                match = re.fullmatch(r"(?:\./)?enron[1-6]/(ham|spam)/[^/]+\.txt",
                                     member.name)
                if not match:
                    continue
                label = match.group(1)
                counts[label] += 1
                text = normalize(tar.extractfile(member).read())
                if not text:
                    counts["empty"] += 1
                    continue
                y = int(label == "spam")
                if text not in records:
                    records[text] = y
                elif records[text] != y:
                    records[text] = -1
        if min(counts["ham"], counts["spam"]) == 0:
            raise ValueError(f"{path} 未找到两类邮件，检查数据包。")
        archives[path.name] = dict(counts, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    texts, labels = zip(*[(t, y) for t, y in records.items() if y != -1])
    info = dict(archives=archives, conflicts=len(records) - len(texts),
                raw=sum(d["ham"] + d["spam"] for d in archives.values()),
                empty=sum(d.get("empty", 0) for d in archives.values()),
                retained=len(texts))
    return np.asarray(texts, dtype=object), np.asarray(labels), info


def split_indices(y, seed):
    """按类别分层拆分为训练、验证和测试集，比例约为 70:15:15。"""
    train, rest = train_test_split(np.arange(len(y)), test_size=0.30,
                                   random_state=seed, stratify=y)
    valid, test = train_test_split(rest, test_size=0.5, random_state=seed,
                                   stratify=y[rest])
    return train, valid, test
