import math
import unicodedata
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


SCRIPT_BUCKETS = [
    "LATIN", "DEVANAGARI", "CYRILLIC", "ARABIC", "CJK", "HANGUL",
    "HIRAGANA", "KATAKANA", "BENGALI", "TAMIL", "TELUGU", "GUJARATI",
    "GURMUKHI", "KANNADA", "MALAYALAM", "ORIYA", "THAI", "GREEK", "HEBREW"
]


def _get_script(ch: str) -> str:
    try:
        name = unicodedata.name(ch, "")
    except ValueError:
        return "OTHER"
    for bucket in SCRIPT_BUCKETS:
        if bucket in name:
            return bucket
    return "OTHER"


class OrthographicEntropyExtractor(BaseEstimator, TransformerMixin):
    """
    Novel structural feature extractor computing:
    1. Normalized Unicode script distribution across 19 major scripts + OTHER.
    2. Shannon character entropy & character-type transition rate (script-switching density).
    3. Diacritic density, uppercase ratio, digit/punctuation ratios, and mean token length.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        bucket_idx = {b: i for i, b in enumerate(SCRIPT_BUCKETS)}
        n_buckets = len(SCRIPT_BUCKETS) + 1  # +1 for OTHER

        for text in X:
            if not text:
                rows.append(np.zeros(n_buckets + 7, dtype=np.float32))
                continue

            length = len(text)
            script_counts = np.zeros(n_buckets, dtype=np.float32)
            char_counts = Counter(text)

            transitions = 0
            prev_script = None
            diacritics = 0
            uppers = 0
            digits = 0
            puncts = 0

            for ch in text:
                cat = unicodedata.category(ch)
                if cat.startswith("M"):
                    diacritics += 1
                elif cat.startswith("Lu"):
                    uppers += 1
                elif cat.startswith("N"):
                    digits += 1
                elif cat.startswith("P"):
                    puncts += 1

                if ch.isalpha():
                    sc = _get_script(ch)
                    idx = bucket_idx.get(sc, n_buckets - 1)
                    script_counts[idx] += 1.0
                    if prev_script is not None and sc != prev_script:
                        transitions += 1
                    prev_script = sc

            alpha_total = max(float(script_counts.sum()), 1.0)
            script_probs = script_counts / alpha_total

            # Shannon character entropy
            entropy = 0.0
            for c in char_counts.values():
                p = c / length
                entropy -= p * math.log2(p)

            words = text.split()
            mean_word_len = sum(len(w) for w in words) / max(len(words), 1)

            extra = np.array([
                entropy / 8.0,
                transitions / alpha_total,
                diacritics / length,
                uppers / length,
                digits / length,
                puncts / length,
                min(mean_word_len / 20.0, 1.0),
            ], dtype=np.float32)

            rows.append(np.concatenate([script_probs, extra]))

        return csr_matrix(np.vstack(rows))


def build_feature_union(cfg: dict) -> FeatureUnion:
    f_cfg = cfg.get("features", {})
    transformers = [
        (
            "char_wb",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=tuple(f_cfg.get("char_wb_ngram_range", (1, 6))),
                max_features=f_cfg.get("char_wb_max_features", 250000),
                sublinear_tf=f_cfg.get("sublinear_tf", True),
                dtype=np.float32,
            ),
        ),
        (
            "char_cross",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=tuple(f_cfg.get("char_ngram_range", (2, 5))),
                max_features=f_cfg.get("char_max_features", 150000),
                sublinear_tf=f_cfg.get("sublinear_tf", True),
                dtype=np.float32,
            ),
        ),
        (
            "word_func",
            TfidfVectorizer(
                analyzer="word",
                token_pattern=r"(?u)\b\w+\b",
                ngram_range=tuple(f_cfg.get("word_ngram_range", (1, 3))),
                max_features=f_cfg.get("word_max_features", 100000),
                sublinear_tf=f_cfg.get("sublinear_tf", True),
                dtype=np.float32,
            ),
        ),
    ]
    if f_cfg.get("use_orthographic_entropy", True):
        transformers.append(("ortho_entropy", OrthographicEntropyExtractor()))

    return FeatureUnion(transformers)
