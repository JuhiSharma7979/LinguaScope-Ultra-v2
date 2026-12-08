import unicodedata
import re
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from .features import build_feature_union


def normalize_text(text: str) -> str:
    """Unicode NFC normalization + whitespace/URL cleanup preserving diacritics."""
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class LinguaScopeUltraModel(BaseEstimator, ClassifierMixin):
    """
    Hierarchical Orthographic-Entropic Ensemble (HOEE):
    - Stage 1: Multi-granularity Char-WB + Cross-Char + Word + Orthographic Entropy
               feeding a Platt-calibrated LinearSVC.
    - Stage 2: Confusion-Aware Margin Refinement (CA-HMR) meta-classifier combining
               calibrated class probabilities with top-k decision margins and entropy.
    """

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.feature_union = None
        self.stage1_clf = None
        self.meta_clf = None
        self.classes_ = None
        self.use_meta = self.config.get("stage2_meta_learner", {}).get("enabled", True)

    def _build_meta_features(self, probs: np.ndarray) -> np.ndarray:
        sorted_probs = np.sort(probs, axis=1)[:, ::-1]
        k = min(self.config.get("stage2_meta_learner", {}).get("top_k_margins", 5), probs.shape[1])
        top_k = sorted_probs[:, :k]
        margins = top_k[:, :1] - top_k[:, 1:] if k > 1 else np.zeros((probs.shape[0], 1))
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1, keepdims=True)
        return np.hstack([probs, top_k, margins, entropy])

    def fit(self, X, y):
        X_clean = [normalize_text(t) for t in X]
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        self.feature_union = build_feature_union(self.config)
        X_feat = self.feature_union.fit_transform(X_clean)

        s1_cfg = self.config.get("stage1_classifier", {})
        base_svm = LinearSVC(
            C=s1_cfg.get("C", 1.5),
            loss=s1_cfg.get("loss", "squared_hinge"),
            dual="auto",
            class_weight=s1_cfg.get("class_weight", "balanced"),
            max_iter=s1_cfg.get("max_iter", 2000),
            random_state=self.config.get("model", {}).get("random_state", 42),
        )

        n_splits = min(self.config.get("model", {}).get("n_folds", 5), np.min(np.unique(y, return_counts=True)[1]))
        n_splits = max(n_splits, 2)

        self.stage1_clf = CalibratedClassifierCV(
            estimator=base_svm,
            method=self.config.get("model", {}).get("calibration_method", "sigmoid"),
            cv=n_splits,
        )

        if self.use_meta and len(self.classes_) > 2:
            oof_probs = np.zeros((len(y), len(self.classes_)), dtype=np.float64)
            skf = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=self.config.get("model", {}).get("random_state", 42),
            )
            for tr_idx, va_idx in skf.split(X_feat, y):
                fold_clf = CalibratedClassifierCV(
                    estimator=LinearSVC(
                        C=s1_cfg.get("C", 1.5),
                        loss=s1_cfg.get("loss", "squared_hinge"),
            dual="auto",
                        class_weight=s1_cfg.get("class_weight", "balanced"),
                        max_iter=s1_cfg.get("max_iter", 2000),
                        random_state=self.config.get("model", {}).get("random_state", 42),
                    ),
                    method="sigmoid",
                    cv=2,
                )
                fold_clf.fit(X_feat[tr_idx], y[tr_idx])
                oof_probs[va_idx] = fold_clf.predict_proba(X_feat[va_idx])

            meta_X = self._build_meta_features(oof_probs)
            self.meta_clf = LogisticRegression(
                C=self.config.get("stage2_meta_learner", {}).get("meta_C", 2.0),
                max_iter=1000,
                random_state=self.config.get("model", {}).get("random_state", 42),
            )
            self.meta_clf.fit(meta_X, y)

        self.stage1_clf.fit(X_feat, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_clean = [normalize_text(t) for t in X]
        X_feat = self.feature_union.transform(X_clean)
        s1_probs = self.stage1_clf.predict_proba(X_feat)
        if self.use_meta and self.meta_clf is not None:
            meta_X = self._build_meta_features(s1_probs)
            return self.meta_clf.predict_proba(meta_X)
        return s1_probs

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_with_confidence(self, X, top_k: int = 3):
        probs = self.predict_proba(X)
        threshold = self.config.get("model", {}).get("confidence_threshold", 0.72)
        results = []
        for row in probs:
            order = np.argsort(row)[::-1][:top_k]
            best_idx = order[0]
            conf = float(row[best_idx])
            results.append({
                "language": str(self.classes_[best_idx]),
                "confidence": round(conf, 6),
                "is_confident": conf >= threshold,
                "top_k": [
                    {"language": str(self.classes_[i]), "probability": round(float(row[i]), 6)}
                    for i in order
                ],
            })
        return results
