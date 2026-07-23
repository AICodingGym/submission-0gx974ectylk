"""
统计文本特征工程（供阶段 4 集成 Stacking 的元特征使用）
======================================================
对应 report/report.md 阶段 2 特征工程 + 阶段 4 Stacking 元特征。

设计原则：
  - 纯 numpy/pandas/re 实现，不依赖 textstat/spacy/pyspellchecker 等重依赖，
    保证在本机和 Kaggle 提交环境均可运行。
  - 覆盖 report 阶段 2 的主要特征类别：
      1. 长度统计
      2. 词汇丰富度
      3. 可读性（近似 Flesch-Kincaid，手写实现）
      4. 语法/错误近似（标点密度、大写错误、重复词比例）
      5. 结构特征（连接词、过渡词、第一人称、问句、引号）
      6. prompt 相关特征（prompt_id one-hot、prompt 内长度 z-score）

这些特征在 report 阶段 2 里是 LightGBM 单模的核心特征，
在阶段 4 里作为 Stacking 元学习器的补充特征（与各基模型 6 维概率拼接），
帮助元学习器捕捉「长度→分数」等 Transformer 不易表达的显式信号。

输出 DataFrame 列名以 feat_ 前缀，便于与概率特征区分。
"""

import re
import string
import numpy as np
import pandas as pd

# 复用 utils 的 prompt 识别
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import detect_prompt, PROMPT_NAMES

# 连接词 / 过渡词列表（report 阶段 2 结构特征）
_CONNECTORS = [
    "however", "therefore", "because", "although", "though", "while",
    "since", "unless", "whereas", "moreover", "furthermore", "additionally",
    "in addition", "consequently", "thus", "hence", "nevertheless",
    "nonetheless", "instead", "despite", "in contrast", "on the other hand",
    "for example", "for instance", "such as", "in conclusion", "in summary",
    "first", "second", "third", "finally", "lastly", "next", "then",
]

# 第一人称代词
_FIRST_PERSON = ["i", "me", "my", "mine", "we", "us", "our", "ours", "myself", "ourselves"]

# 复杂词近似：>= 8 个字符的词视为"复杂词"（report 阶段 2 用 >=3 音节，这里用字符数近似）
_LONG_WORD_LEN = 8

# 句子分隔符
_SENT_SPLIT = re.compile(r"[.!?]+")


def _split_sentences(text):
    """简单分句：按 .!? 切分，返回句子列表（去空白）。"""
    sents = _SENT_SPLIT.split(text)
    return [s.strip() for s in sents if s.strip()]


def _split_paragraphs(text):
    """按连续换行分段。"""
    paras = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paras if p.strip()]


def _word_list(text_lower):
    """分词（小写），保留字母数字词。"""
    return re.findall(r"[a-z0-9']+", text_lower)


def _safe_div(a, b):
    return float(a) / float(b) if b else 0.0


def _flesch_kincaid_grade(n_words, n_sentences, n_syllables):
    """近似 Flesch-Kincaid 年级水平。

    FK = 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59
    音节数用近似：每词按元音组计数（至少 1）。
    """
    if n_words == 0 or n_sentences == 0:
        return 0.0
    asl = _safe_div(n_words, n_sentences)        # 平均句长
    asw = _safe_div(n_syllables, n_words)        # 每词音节
    return 0.39 * asl + 11.8 * asw - 15.59


def _count_syllables(word):
    """近似音节计数：元音连续组数，至少 1。"""
    word = word.lower().strip()
    if not word:
        return 0
    # 去掉结尾 e 的常见情况（silent e）
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups) if groups else 1
    if n > 1 and word.endswith("e"):
        n -= 1
    return max(n, 1)


def _text_to_features_single(text):
    """对单条文本计算所有统计特征，返回 dict。"""
    if not isinstance(text, str) or len(text) == 0:
        text = ""

    text_lower = text.lower()
    words = _word_list(text_lower)
    n_words = len(words)
    n_chars = len(text)
    sentences = _split_sentences(text)
    n_sentences = max(len(sentences), 1)
    paragraphs = _split_paragraphs(text)
    n_paragraphs = max(len(paragraphs), 1)

    unique_words = set(words)
    n_unique = len(unique_words)

    # ---- 1. 长度统计 ----
    feat = {}
    feat["feat_n_chars"] = n_chars
    feat["feat_n_words"] = n_words
    feat["feat_n_sentences"] = len(sentences)
    feat["feat_n_paragraphs"] = len(paragraphs)
    feat["feat_avg_sentence_len"] = _safe_div(n_words, n_sentences)
    feat["feat_avg_sentence_chars"] = _safe_div(n_chars, n_sentences)
    feat["feat_max_paragraph_len"] = max((len(p) for p in paragraphs), default=0)
    feat["feat_avg_paragraph_len"] = _safe_div(n_chars, n_paragraphs)
    feat["feat_chars_per_word"] = _safe_div(n_chars, max(n_words, 1))

    # ---- 2. 词汇丰富度 ----
    feat["feat_ttr"] = _safe_div(n_unique, max(n_words, 1))             # 型符比
    feat["feat_n_unique"] = n_unique
    # 长词比例（复杂词近似）
    long_words = [w for w in words if len(w) >= _LONG_WORD_LEN]
    feat["feat_long_word_ratio"] = _safe_div(len(long_words), max(n_words, 1))
    # 平均词长
    feat["feat_mean_word_len"] = _safe_div(sum(len(w) for w in words), max(n_words, 1))
    # 词长标准差
    if n_words > 1:
        wl = np.array([len(w) for w in words], dtype=np.float64)
        feat["feat_std_word_len"] = float(wl.std())
    else:
        feat["feat_std_word_len"] = 0.0

    # ---- 3. 可读性（近似 Flesch-Kincaid）----
    n_syllables = sum(_count_syllables(w) for w in words)
    feat["feat_n_syllables"] = n_syllables
    feat["feat_syllables_per_word"] = _safe_div(n_syllables, max(n_words, 1))
    fk = _flesch_kincaid_grade(n_words, n_sentences, n_syllables)
    feat["feat_flesch_kincaid"] = fk
    # 自动可读性指数 ARI
    feat["feat_ari"] = (
        4.71 * _safe_div(n_chars, max(n_words, 1))
        + 0.5 * _safe_div(n_words, n_sentences)
        - 21.43
    )

    # ---- 4. 语法 / 错误近似 ----
    # 标点密度
    n_punct = sum(1 for c in text if c in string.punctuation)
    feat["feat_punct_density"] = _safe_div(n_punct, max(n_chars, 1))
    # 逗号密度
    feat["feat_comma_count"] = text.count(",")
    feat["feat_comma_density"] = _safe_div(text.count(","), max(n_words, 1))
    # 大写错误近似：句首小写的句子数 / 总句数（正常英文句首应大写）
    lower_start = sum(1 for s in sentences if s and s[0].islower())
    feat["feat_lowercase_start_ratio"] = _safe_div(lower_start, max(len(sentences), 1))
    # 重复词比例（连续重复）
    repeat = sum(1 for i in range(1, len(words)) if words[i] == words[i - 1])
    feat["feat_repeat_word_ratio"] = _safe_div(repeat, max(n_words, 1))
    # 拼写错误近似：非 ASCII / 含数字的词比例（粗略）
    weird = sum(1 for w in words if not w.isalpha())
    feat["feat_nonalpha_word_ratio"] = _safe_div(weird, max(n_words, 1))

    # ---- 5. 结构特征 ----
    # 连接词命中
    connector_hits = sum(1 for c in _CONNECTORS if c in text_lower)
    feat["feat_n_connectors"] = connector_hits
    feat["feat_connector_density"] = _safe_div(connector_hits, max(n_words, 1))
    # 第一人称比例
    first_person = sum(1 for w in words if w in _FIRST_PERSON)
    feat["feat_first_person_ratio"] = _safe_div(first_person, max(n_words, 1))
    # 问句数
    feat["feat_n_questions"] = text.count("?")
    # 引号数
    feat["feat_n_quotes"] = text.count('"') + text.count("''") + text.count("``")
    # 感叹号
    feat["feat_n_exclamations"] = text.count("!")

    return feat


def build_stat_features(train_df, test_df, text_col="full_text"):
    """对 train/test 构建统计特征 DataFrame。

    包含：
      - 基础统计特征（feat_* 前缀）
      - prompt_id（0..6 或 -1）
      - prompt one-hot（prompt_0 .. prompt_6）
      - prompt 内长度的 z-score（feat_n_chars_prompt_z）

    Args:
        train_df : DataFrame，含 text_col 列
        test_df  : DataFrame，含 text_col 列
        text_col : 文本列名

    Returns:
        (feat_train, feat_test) : 两个 DataFrame，行对齐输入，列为特征。
    """
    print("[特征] 构建统计文本特征 ...")

    # ---- 基础统计特征 ----
    def _featurize(df):
        rows = []
        for t in df[text_col].values:
            rows.append(_text_to_features_single(t))
        return pd.DataFrame(rows, index=df.index)

    feat_train = _featurize(train_df)
    feat_test = _featurize(test_df)
    print(f"[特征] 基础统计特征: {feat_train.shape[1]} 维")

    # ---- prompt 识别 + one-hot + prompt 内长度 z-score ----
    # prompt_id
    train_pid = train_df[text_col].apply(detect_prompt).values
    test_pid = test_df[text_col].apply(detect_prompt).values
    feat_train["prompt_id"] = train_pid
    feat_test["prompt_id"] = test_pid

    # prompt one-hot（7 个 prompt，-1 全 0）
    for i in range(len(PROMPT_NAMES)):
        col = f"prompt_{i}"
        feat_train[col] = (train_pid == i).astype(int)
        feat_test[col] = (test_pid == i).astype(int)

    # prompt 内长度 z-score（用 train 的同 prompt 均值/标准差归一化，test 复用）
    chars_train = feat_train["feat_n_chars"].values.astype(np.float64)
    chars_test = feat_test["feat_n_chars"].values.astype(np.float64)
    z_train = np.zeros(len(feat_train))
    z_test = np.zeros(len(feat_test))
    for pid in range(len(PROMPT_NAMES)):
        mask_tr = train_pid == pid
        if mask_tr.sum() > 1:
            mu = chars_train[mask_tr].mean()
            sigma = chars_train[mask_tr].std()
            if sigma < 1e-6:
                sigma = 1.0
            z_train[mask_tr] = (chars_train[mask_tr] - mu) / sigma
            mask_te = test_pid == pid
            z_test[mask_te] = (chars_test[mask_te] - mu) / sigma
    # 未知 prompt（-1）的 z-score 置 0
    feat_train["feat_n_chars_prompt_z"] = z_train
    feat_test["feat_n_chars_prompt_z"] = z_test

    print(f"[特征] 统计特征总计: {feat_train.shape[1]} 维 "
          f"(含 prompt_id + {len(PROMPT_NAMES)} one-hot + prompt z-score)")

    return feat_train, feat_test


if __name__ == "__main__":
    # 自测：对 train 前 5 条构建特征并打印
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train = pd.read_csv(os.path.join(BASE_DIR, "data", "train.csv")).head(5)
    test = pd.read_csv(os.path.join(BASE_DIR, "data", "test.csv")).head(5)
    ft, fe = build_stat_features(train, test)
    print("\n=== train features ===")
    print(ft.to_string())
    print(f"\ntrain shape={ft.shape}, test shape={fe.shape}")
