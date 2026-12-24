"""Tier-1 Classical Pure-NLP ABSA Models for UIT-ViSFD.

Supports three classical architectures on top of the ``FeatureUnion`` pipeline:
1. ``svm_2stage``: Per-aspect 2-Stage Pipeline
   - Stage 1: Calibrated LinearSVC binary Aspect Detection with per-aspect
     probability threshold tuned on ``dev`` to maximize F1.
   - Stage 2: Calibrated LinearSVC 3-class Polarity Classifier trained on
     mentioned examples (``y > 0``) with ``class_weight="balanced"``.
2. ``logreg_2stage``: Per-aspect 2-Stage Logistic Regression
   - ``C`` tuned on ``dev``, ``class_weight="balanced"``, with per-aspect
     Stage-1 threshold tuning on ``dev``.
3. ``svm_direct4``: Direct 4-class Multi-output Calibrated LinearSVC baseline
   (used for the 2-stage vs direct 4-class ablation study).

Provides calibrated probability predictions ``(y_pred, y_prob)``, linear
feature-attribution interpretability via ``explain(text)``, and clean
``joblib`` checkpoint persistence via ``save(dir)`` / ``load(dir)``.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from src.models.classical.features import build_feature_pipeline

try:
    from src.config import ASPECTS, ID_TO_LABEL, LABEL_TO_ID, SEED
except ImportError:
    ASPECTS = [
        "BATTERY",
        "CAMERA",
        "DESIGN",
        "FEATURES",
        "GENERAL",
        "PERFORMANCE",
        "PRICE",
        "SCREEN",
        "SER&ACC",
        "STORAGE",
    ]
    LABEL_TO_ID = {"None": 0, "Negative": 1, "Neutral": 2, "Positive": 3}
    ID_TO_LABEL = {0: "None", 1: "Negative", 2: "Neutral", 3: "Positive"}
    SEED = 42


VALID_MODEL_TYPES = ("svm_2stage", "logreg_2stage", "svm_direct4")


def _make_calibrated_classifier(
    base_estimator: Any,
    method: str = "sigmoid",
    cv: int = 3,
) -> CalibratedClassifierCV:
    """Create a CalibratedClassifierCV compatible across scikit-learn versions."""
    sig = inspect.signature(CalibratedClassifierCV.__init__)
    if "estimator" in sig.parameters:
        return CalibratedClassifierCV(estimator=base_estimator, method=method, cv=cv)
    return CalibratedClassifierCV(base_estimator=base_estimator, method=method, cv=cv)


def _make_linear_svc(
    C: float,
    class_weight: Optional[Union[str, Dict[int, float]]],
    random_state: int,
    n_samples: int,
    n_features: int,
    max_iter: int = 2000,
) -> LinearSVC:
    """Create a LinearSVC with explicit dual setting (warning-free across sklearn versions)."""
    use_dual = bool(n_samples <= n_features)
    return LinearSVC(
        C=float(C),
        class_weight=class_weight,
        random_state=int(random_state),
        max_iter=int(max_iter),
        dual=use_dual,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _predict_proba_safe(estimator: Any, X: sparse.spmatrix) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(probs, classes)`` even for uncalibrated LinearSVC fallback estimators."""
    classes = np.asarray(estimator.classes_)
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(X), dtype=np.float64)
        return probs, classes

    # Fallback for uncalibrated LinearSVC (only triggered on ultra-tiny toy splits)
    scores = np.asarray(estimator.decision_function(X), dtype=np.float64)
    if len(classes) == 1:
        return np.ones((X.shape[0], 1), dtype=np.float64), classes
    if scores.ndim == 1:
        p1 = _sigmoid(scores)
        probs = np.stack([1.0 - p1, p1], axis=-1)
        return probs, classes
    return _softmax(scores), classes


def _extract_linear_weights(estimator: Any) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Extract linear ``coef_`` matrix (averaged over calibration folds if calibrated)."""
    classes = np.asarray(getattr(estimator, "classes_", []))
    if isinstance(estimator, DummyClassifier):
        return None, classes
    if isinstance(estimator, CalibratedClassifierCV):
        coefs = []
        for cc in getattr(estimator, "calibrated_classifiers_", []):
            base = getattr(cc, "estimator", getattr(cc, "base_estimator", None))
            if base is not None and hasattr(base, "coef_"):
                coefs.append(np.asarray(base.coef_, dtype=np.float64))
        if coefs:
            return np.mean(coefs, axis=0), classes
        return None, classes
    if hasattr(estimator, "coef_"):
        return np.asarray(estimator.coef_, dtype=np.float64), classes
    return None, classes


def _get_class_weight_vector(
    coef: Optional[np.ndarray],
    classes: np.ndarray,
    target_class: int,
) -> Optional[np.ndarray]:
    """Return the 1D weight vector corresponding to ``target_class``."""
    if coef is None or len(classes) == 0:
        return None
    matches = np.where(classes == target_class)[0]
    if len(matches) == 0:
        return None
    idx = int(matches[0])
    if coef.ndim == 1:
        return coef if idx == 1 else -coef
    if coef.shape[0] == 1 and len(classes) == 2:
        return coef[0] if idx == 1 else -coef[0]
    if idx < coef.shape[0]:
        return coef[idx]
    return None


def _parse_feature_name(raw_name: str) -> Tuple[str, str]:
    """Split a ``FeatureUnion`` name like ``word__pin_trâu`` into ``(group, display)``."""
    if "__" in raw_name:
        group, rest = raw_name.split("__", 1)
        return group, rest
    return "feature", raw_name


class ClassicalABSAModel:
    """Tier-1 Classical Pure-NLP ABSA Model supporting 2-stage and direct 4-class pipelines.

    Attributes:
        model_type: One of ``"svm_2stage"``, ``"logreg_2stage"``, ``"svm_direct4"``.
        aspects: Canonical ordered list of 10 UIT-ViSFD aspects.
        thresholds_: Per-aspect Stage-1 probability thresholds (shape ``(10,)``).
        vectorizer: Fitted scikit-learn ``FeatureUnion``.
    """

    def __init__(
        self,
        model_type: str = "svm_2stage",
        use_word_ngram: bool = True,
        use_char_ngram: bool = True,
        use_lexicon: bool = True,
        C_ad: float = 1.0,
        C_pol: float = 0.5,
        ad_class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
        pol_class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
        direct_class_weight: Optional[Union[str, Dict[int, float]]] = None,
        calibration_cv: int = 3,
        max_word_features: Optional[int] = 45000,
        max_char_features: Optional[int] = 75000,
        word_min_df: int = 2,
        char_min_df: int = 3,
        lexicon_weight: float = 0.35,
        text_field: str = "text_segmented",
        aspects: Optional[Sequence[str]] = None,
        random_state: int = SEED,
    ) -> None:
        if model_type not in VALID_MODEL_TYPES:
            raise ValueError(
                f"Unsupported model_type={model_type!r}. Choose from {VALID_MODEL_TYPES}."
            )

        self.model_type = model_type
        self.use_word_ngram = bool(use_word_ngram)
        self.use_char_ngram = bool(use_char_ngram)
        self.use_lexicon = bool(use_lexicon)
        self.C_ad = float(C_ad)
        self.C_pol = float(C_pol)
        self.ad_class_weight = ad_class_weight
        self.pol_class_weight = pol_class_weight
        self.direct_class_weight = direct_class_weight
        self.calibration_cv = int(calibration_cv)
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.word_min_df = int(word_min_df)
        self.char_min_df = int(char_min_df)
        self.lexicon_weight = float(lexicon_weight)
        self.text_field = str(text_field)
        self.aspects: List[str] = list(aspects) if aspects is not None else list(ASPECTS)
        self.random_state = int(random_state)

        self.vectorizer = self._create_vectorizer()
        self.stage1_models_: List[Any] = []
        self.stage2_models_: List[Any] = []
        self.direct_models_: List[Any] = []
        self.thresholds_: np.ndarray = np.full(len(self.aspects), 0.5, dtype=np.float64)
        self.feature_names_: Optional[np.ndarray] = None
        self.is_fitted_: bool = False

    def _create_vectorizer(self):
        return build_feature_pipeline(
            use_word_ngram=self.use_word_ngram,
            use_char_ngram=self.use_char_ngram,
            use_lexicon=self.use_lexicon,
            max_word_features=self.max_word_features,
            max_char_features=self.max_char_features,
            word_min_df=self.word_min_df,
            char_min_df=self.char_min_df,
            lexicon_weight=self.lexicon_weight,
            aspects=self.aspects,
        )

    def _fit_single_classifier(
        self,
        X: sparse.spmatrix,
        y: np.ndarray,
        C: float,
        class_weight: Optional[Union[str, Dict[int, float]]],
        use_logreg: bool,
        calibrate_svm: bool = True,
    ) -> Any:
        """Fit one linear classifier robustly, guarding against rare/single-class edge cases."""
        unique_classes, counts = np.unique(y, return_counts=True)
        if len(unique_classes) <= 1:
            constant_val = int(unique_classes[0]) if len(unique_classes) == 1 else 0
            dummy = DummyClassifier(strategy="constant", constant=constant_val)
            dummy.fit(X, y)
            return dummy

        min_count = int(np.min(counts))

        if use_logreg:
            clf = LogisticRegression(
                C=float(C),
                class_weight=class_weight,
                max_iter=500,
                solver="lbfgs",
                random_state=self.random_state,
            )
            clf.fit(X, y)
            return clf

        base_svc = _make_linear_svc(
            C=C,
            class_weight=class_weight,
            random_state=self.random_state,
            n_samples=X.shape[0],
            n_features=X.shape[1],
        )
        if calibrate_svm and min_count >= 2:
            cv_folds = min(self.calibration_cv, min_count)
            cal = _make_calibrated_classifier(base_svc, method="sigmoid", cv=cv_folds)
            cal.fit(X, y)
            return cal

        base_svc.fit(X, y)
        return base_svc

    def fit_vectorizer(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Fit the feature pipeline on ``texts`` and return sparse matrix ``X``."""
        self.vectorizer = self._create_vectorizer()
        X = self.vectorizer.fit_transform(texts)
        self.feature_names_ = self.vectorizer.get_feature_names_out()
        return X

    def transform_texts(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Transform raw/preprocessed strings using the fitted vectorizer."""
        return self.vectorizer.transform(texts)

    def fit_stage1_from_features(
        self,
        X_train: sparse.spmatrix,
        y_train: np.ndarray,
    ) -> "ClassicalABSAModel":
        """Fit only Stage-1 binary Aspect Detection classifiers (for fast decoupled tuning)."""
        if self.model_type not in ("svm_2stage", "logreg_2stage"):
            raise ValueError("fit_stage1_from_features is only valid for 2-stage models.")
        y_arr = np.asarray(y_train, dtype=np.int64)
        n_aspects = len(self.aspects)
        use_logreg = self.model_type == "logreg_2stage"

        self.stage1_models_ = []
        self.thresholds_ = np.full(n_aspects, 0.5, dtype=np.float64)
        for a_idx in range(n_aspects):
            y_bin = (y_arr[:, a_idx] > 0).astype(np.int64)
            clf_s1 = self._fit_single_classifier(
                X_train,
                y_bin,
                C=self.C_ad,
                class_weight=self.ad_class_weight,
                use_logreg=use_logreg,
                calibrate_svm=True,
            )
            self.stage1_models_.append(clf_s1)
        return self

    def fit_stage2_from_features(
        self,
        X_train: sparse.spmatrix,
        y_train: np.ndarray,
    ) -> "ClassicalABSAModel":
        """Fit only Stage-2 3-class Polarity classifiers on mentioned examples (y > 0)."""
        if self.model_type not in ("svm_2stage", "logreg_2stage"):
            raise ValueError("fit_stage2_from_features is only valid for 2-stage models.")
        y_arr = np.asarray(y_train, dtype=np.int64)
        n_aspects = len(self.aspects)
        use_logreg = self.model_type == "logreg_2stage"

        self.stage2_models_ = []
        for a_idx in range(n_aspects):
            y_col = y_arr[:, a_idx]
            active_mask = y_col > 0
            if np.any(active_mask):
                X_active = X_train[active_mask]
                y_pol = y_col[active_mask]
                clf_s2 = self._fit_single_classifier(
                    X_active,
                    y_pol,
                    C=self.C_pol,
                    class_weight=self.pol_class_weight,
                    use_logreg=use_logreg,
                    calibrate_svm=True,
                )
            else:
                clf_s2 = DummyClassifier(strategy="constant", constant=3)
                clf_s2.fit(X_train[:1], np.array([3], dtype=np.int64))
            self.stage2_models_.append(clf_s2)
        if len(self.stage1_models_) == n_aspects:
            self.is_fitted_ = True
        return self

    def predict_stage1_probs(self, X: sparse.spmatrix) -> np.ndarray:
        """Compute Stage-1 presence probabilities ``(N, 10)`` without needing Stage 2."""
        n_samples = X.shape[0]
        n_aspects = len(self.aspects)
        p_present = np.zeros((n_samples, n_aspects), dtype=np.float64)
        for a_idx in range(n_aspects):
            probs_s1, classes_s1 = _predict_proba_safe(self.stage1_models_[a_idx], X)
            pos_matches = np.where(classes_s1 == 1)[0]
            if len(pos_matches) > 0:
                p_present[:, a_idx] = np.clip(probs_s1[:, int(pos_matches[0])], 0.0, 1.0)
        return p_present

    def tune_stage1_thresholds_fast(
        self,
        X_dev: sparse.spmatrix,
        y_dev: np.ndarray,
        grid: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Tune per-aspect AD thresholds using Stage-1 probs only; returns (thresholds, bin_preds)."""
        y_arr = np.asarray(y_dev, dtype=np.int64)
        p_present = self.predict_stage1_probs(X_dev)
        if grid is None:
            grid = np.linspace(0.05, 0.85, 81)

        tuned = np.full(len(self.aspects), 0.5, dtype=np.float64)
        bin_preds = np.zeros_like(y_arr)
        for a_idx in range(len(self.aspects)):
            y_bin_true = (y_arr[:, a_idx] > 0).astype(np.int64)
            if y_bin_true.sum() == 0:
                continue
            scores_a = p_present[:, a_idx]
            best_tau = 0.5
            best_f1 = -1.0
            for tau in grid:
                pred_bin = (scores_a >= tau).astype(np.int64)
                f1 = float(f1_score(y_bin_true, pred_bin, zero_division=0))
                if (f1 > best_f1 + 1e-9) or (
                    abs(f1 - best_f1) <= 1e-9 and abs(tau - 0.5) < abs(best_tau - 0.5)
                ):
                    best_f1 = f1
                    best_tau = float(tau)
            tuned[a_idx] = round(best_tau, 4)
            bin_preds[:, a_idx] = (scores_a >= best_tau).astype(np.int64)
        self.thresholds_ = tuned
        return tuned, bin_preds

    def fit_from_features(
        self,
        X_train: sparse.spmatrix,
        y_train: np.ndarray,
        X_dev: Optional[sparse.spmatrix] = None,
        y_dev: Optional[np.ndarray] = None,
        tune_thresholds: bool = True,
        threshold_metric: str = "ad_f1",
    ) -> "ClassicalABSAModel":
        """Fit per-aspect classifiers directly from precomputed feature matrices."""
        y_arr = np.asarray(y_train, dtype=np.int64)
        n_aspects = len(self.aspects)
        if y_arr.ndim != 2 or y_arr.shape[1] != n_aspects:
            raise ValueError(
                f"Expected y_train shape (N, {n_aspects}), got {y_arr.shape}."
            )

        self.stage1_models_ = []
        self.stage2_models_ = []
        self.direct_models_ = []
        self.thresholds_ = np.full(n_aspects, 0.5, dtype=np.float64)

        if self.model_type in ("svm_2stage", "logreg_2stage"):
            self.fit_stage1_from_features(X_train, y_arr)
            self.fit_stage2_from_features(X_train, y_arr)

        elif self.model_type == "svm_direct4":
            for a_idx in range(n_aspects):
                y_col = y_arr[:, a_idx]
                clf_direct = self._fit_single_classifier(
                    X_train,
                    y_col,
                    C=self.C_ad,
                    class_weight=self.direct_class_weight,
                    use_logreg=False,
                    calibrate_svm=True,
                )
                self.direct_models_.append(clf_direct)

        self.is_fitted_ = True

        if (
            tune_thresholds
            and self.model_type in ("svm_2stage", "logreg_2stage")
            and X_dev is not None
            and y_dev is not None
        ):
            self.tune_thresholds_from_features(X_dev, y_dev, metric=threshold_metric)

        return self

    def fit(
        self,
        train_texts: Sequence[str],
        y_train: np.ndarray,
        dev_texts: Optional[Sequence[str]] = None,
        y_dev: Optional[np.ndarray] = None,
        tune_thresholds: bool = True,
        threshold_metric: str = "ad_f1",
    ) -> "ClassicalABSAModel":
        """Fit feature vectorizer + classifiers, and optionally tune Stage-1 thresholds on dev."""
        X_train = self.fit_vectorizer(train_texts)
        X_dev = self.transform_texts(dev_texts) if dev_texts is not None else None
        return self.fit_from_features(
            X_train=X_train,
            y_train=y_train,
            X_dev=X_dev,
            y_dev=y_dev,
            tune_thresholds=tune_thresholds,
            threshold_metric=threshold_metric,
        )

    def _predict_stage_probs(
        self, X: sparse.spmatrix
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute Stage-1 presence probs ``(N, 10)``, Stage-2 polarity probs ``(N, 10, 3)``,
        and combined 4-class probs ``(N, 10, 4)`` for 2-stage models."""
        n_samples = X.shape[0]
        n_aspects = len(self.aspects)
        p_present = np.zeros((n_samples, n_aspects), dtype=np.float64)
        p_pol = np.zeros((n_samples, n_aspects, 3), dtype=np.float64)
        y_prob = np.zeros((n_samples, n_aspects, 4), dtype=np.float64)

        for a_idx in range(n_aspects):
            # Stage 1: P(present | x)
            probs_s1, classes_s1 = _predict_proba_safe(self.stage1_models_[a_idx], X)
            pos_matches = np.where(classes_s1 == 1)[0]
            if len(pos_matches) > 0:
                p_pres_a = probs_s1[:, int(pos_matches[0])]
            else:
                p_pres_a = np.zeros(n_samples, dtype=np.float64)
            p_pres_a = np.clip(p_pres_a, 0.0, 1.0)
            p_present[:, a_idx] = p_pres_a

            # Stage 2: P(polarity in {1, 2, 3} | present, x)
            probs_s2, classes_s2 = _predict_proba_safe(self.stage2_models_[a_idx], X)
            for c_pos, cls_id in enumerate(classes_s2):
                cls_int = int(cls_id)
                if 1 <= cls_int <= 3:
                    p_pol[:, a_idx, cls_int - 1] = probs_s2[:, c_pos]

            row_sums = p_pol[:, a_idx, :].sum(axis=1, keepdims=True)
            zero_mask = (row_sums <= 0.0).ravel()
            if np.any(zero_mask):
                p_pol[zero_mask, a_idx, 2] = 1.0  # fallback to Positive
                row_sums = p_pol[:, a_idx, :].sum(axis=1, keepdims=True)
            p_pol[:, a_idx, :] /= row_sums

            # Exact probabilistic chain rule: P(0) + P(1) + P(2) + P(3) = 1.0
            y_prob[:, a_idx, 0] = 1.0 - p_pres_a
            y_prob[:, a_idx, 1:] = p_pres_a[:, None] * p_pol[:, a_idx, :]

        return p_present, p_pol, y_prob

    def tune_thresholds_from_features(
        self,
        X_dev: sparse.spmatrix,
        y_dev: np.ndarray,
        metric: str = "ad_f1",
        grid: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Grid-search per-aspect Stage-1 detection thresholds on ``dev`` to maximize F1."""
        if self.model_type not in ("svm_2stage", "logreg_2stage"):
            return self.thresholds_

        y_arr = np.asarray(y_dev, dtype=np.int64)
        p_present, p_pol, _ = self._predict_stage_probs(X_dev)
        if grid is None:
            grid = np.linspace(0.05, 0.85, 81)

        tuned = np.full(len(self.aspects), 0.5, dtype=np.float64)
        for a_idx in range(len(self.aspects)):
            y_true_a = y_arr[:, a_idx]
            y_bin_true = (y_true_a > 0).astype(np.int64)
            if y_bin_true.sum() == 0:
                tuned[a_idx] = 0.5
                continue

            pol_pred_a = np.argmax(p_pol[:, a_idx, :], axis=1) + 1  # in {1, 2, 3}
            scores_a = p_present[:, a_idx]

            best_tau = 0.5
            best_primary = -1.0
            best_secondary = -1.0

            for tau in grid:
                pred_bin = (scores_a >= tau).astype(np.int64)
                ad_f1 = float(f1_score(y_bin_true, pred_bin, zero_division=0))

                pred_full = np.where(pred_bin == 1, pol_pred_a, 0)
                tp_joint = int(np.sum((y_true_a > 0) & (pred_full == y_true_a)))
                pred_pos = int(np.sum(pred_full > 0))
                gold_pos = int(np.sum(y_true_a > 0))
                joint_f1 = (
                    (2.0 * tp_joint) / (pred_pos + gold_pos)
                    if (pred_pos + gold_pos) > 0
                    else 0.0
                )

                if metric == "joint_f1":
                    primary, secondary = joint_f1, ad_f1
                elif metric == "combined":
                    primary, secondary = 0.5 * ad_f1 + 0.5 * joint_f1, ad_f1
                else:
                    primary, secondary = ad_f1, joint_f1

                if (primary > best_primary + 1e-9) or (
                    abs(primary - best_primary) <= 1e-9
                    and (
                        secondary > best_secondary + 1e-9
                        or (
                            abs(secondary - best_secondary) <= 1e-9
                            and abs(tau - 0.5) < abs(best_tau - 0.5)
                        )
                    )
                ):
                    best_primary = primary
                    best_secondary = secondary
                    best_tau = float(tau)

            tuned[a_idx] = round(best_tau, 4)

        self.thresholds_ = tuned
        return self.thresholds_

    def tune_thresholds(
        self,
        dev_texts: Sequence[str],
        y_dev: np.ndarray,
        metric: str = "ad_f1",
        grid: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Grid-search per-aspect Stage-1 detection thresholds on ``dev_texts``."""
        X_dev = self.transform_texts(dev_texts)
        return self.tune_thresholds_from_features(X_dev, y_dev, metric=metric, grid=grid)

    def predict_from_features(
        self, X: sparse.spmatrix
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict ``(y_pred, y_prob)`` from a precomputed sparse feature matrix."""
        if not self.is_fitted_:
            raise RuntimeError("ClassicalABSAModel must be fitted before calling predict.")

        n_samples = X.shape[0]
        n_aspects = len(self.aspects)

        if self.model_type in ("svm_2stage", "logreg_2stage"):
            p_present, p_pol, y_prob = self._predict_stage_probs(X)
            y_pred = np.zeros((n_samples, n_aspects), dtype=np.int64)
            for a_idx in range(n_aspects):
                active = p_present[:, a_idx] >= self.thresholds_[a_idx]
                pol_cls = np.argmax(p_pol[:, a_idx, :], axis=1) + 1
                y_pred[:, a_idx] = np.where(active, pol_cls, 0)
            return y_pred, y_prob.astype(np.float32)

        # Direct 4-class SVM
        y_prob = np.zeros((n_samples, n_aspects, 4), dtype=np.float64)
        for a_idx in range(n_aspects):
            probs_4, classes_4 = _predict_proba_safe(self.direct_models_[a_idx], X)
            for c_pos, cls_id in enumerate(classes_4):
                cls_int = int(cls_id)
                if 0 <= cls_int <= 3:
                    y_prob[:, a_idx, cls_int] = probs_4[:, c_pos]
            row_sums = y_prob[:, a_idx, :].sum(axis=1, keepdims=True)
            zero_mask = (row_sums <= 0.0).ravel()
            if np.any(zero_mask):
                y_prob[zero_mask, a_idx, 0] = 1.0
                row_sums = y_prob[:, a_idx, :].sum(axis=1, keepdims=True)
            y_prob[:, a_idx, :] /= row_sums

        y_pred = np.argmax(y_prob, axis=2).astype(np.int64)
        return y_pred, y_prob.astype(np.float32)

    def predict(
        self, texts: Union[str, Sequence[str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict 10-aspect sentiment labels and calibrated 4-class probabilities.

        Args:
            texts: A list/sequence of Vietnamese reviews (or a single string).

        Returns:
            Tuple ``(y_pred, y_prob)``:
            - ``y_pred``: ``np.ndarray`` of shape ``(N, 10)``, ``int64`` in ``{0, 1, 2, 3}``.
            - ``y_prob``: ``np.ndarray`` of shape ``(N, 10, 4)``, ``float32`` summing to 1.0.
        """
        if isinstance(texts, str):
            text_list = [texts]
        else:
            text_list = list(texts)
        if len(text_list) == 0:
            n_aspects = len(self.aspects)
            return (
                np.zeros((0, n_aspects), dtype=np.int64),
                np.zeros((0, n_aspects, 4), dtype=np.float32),
            )
        X = self.transform_texts(text_list)
        return self.predict_from_features(X)

    def explain(
        self,
        text: str,
        top_k: int = 8,
        include_none: bool = False,
    ) -> Dict[str, Any]:
        """Explain predictions on a single Vietnamese review using exact linear attributions.

        Computes exact per-feature linear contributions ``x_j * w_j`` from Stage-1
        (Aspect Detection) and Stage-2 (Polarity) or Direct 4-class models, returning
        top contributing word TF-IDF, char TF-IDF, and linguistic features per aspect.

        Args:
            text: Input review text (preprocessed to match training text_field).
            top_k: Number of top contributing features to return per aspect.
            include_none: If True, include explanations even for ``None`` aspects.

        Returns:
            Dictionary ready for Demo UI interpretability rendering.
        """
        if not self.is_fitted_:
            raise RuntimeError("ClassicalABSAModel must be fitted before calling explain.")

        X = self.transform_texts([text])
        y_pred, y_prob = self.predict_from_features(X)
        pred_row = y_pred[0]
        prob_row = y_prob[0]

        feature_names = (
            self.feature_names_
            if self.feature_names_ is not None
            else self.vectorizer.get_feature_names_out()
        )
        X_csr = X.tocsr()
        nz_cols = X_csr.indices
        nz_vals = X_csr.data.astype(np.float64)

        predictions_dict: Dict[str, Dict[str, Any]] = {}
        detected_aspects: List[str] = []
        explanations: Dict[str, Dict[str, Any]] = {}

        for a_idx, aspect in enumerate(self.aspects):
            pred_id = int(pred_row[a_idx])
            probs = [float(p) for p in prob_row[a_idx]]
            label = ID_TO_LABEL[pred_id]
            conf = float(probs[pred_id])

            predictions_dict[aspect] = {
                "label": label,
                "label_id": pred_id,
                "confidence": conf,
                "probs": probs,
            }
            if pred_id > 0:
                detected_aspects.append(aspect)

            if pred_id == 0 and not include_none:
                continue

            ad_contribs = np.zeros(len(nz_cols), dtype=np.float64)
            pol_contribs = np.zeros(len(nz_cols), dtype=np.float64)

            if self.model_type in ("svm_2stage", "logreg_2stage"):
                coef_s1, classes_s1 = _extract_linear_weights(self.stage1_models_[a_idx])
                w_ad = _get_class_weight_vector(coef_s1, classes_s1, target_class=1)
                if w_ad is not None and len(nz_cols) > 0:
                    ad_contribs = nz_vals * w_ad[nz_cols]

                target_pol = pred_id if pred_id > 0 else int(np.argmax(probs[1:]) + 1)
                coef_s2, classes_s2 = _extract_linear_weights(self.stage2_models_[a_idx])
                w_pol = _get_class_weight_vector(coef_s2, classes_s2, target_class=target_pol)
                if w_pol is not None and len(nz_cols) > 0:
                    pol_contribs = nz_vals * w_pol[nz_cols]

                combined = ad_contribs + pol_contribs
            else:
                coef_d, classes_d = _extract_linear_weights(self.direct_models_[a_idx])
                w_d = _get_class_weight_vector(coef_d, classes_d, target_class=pred_id)
                if w_d is not None and len(nz_cols) > 0:
                    pol_contribs = nz_vals * w_d[nz_cols]
                combined = pol_contribs

            entries: List[Dict[str, Any]] = []
            for local_i, col_idx in enumerate(nz_cols):
                raw_fname = str(feature_names[col_idx])
                group, display = _parse_feature_name(raw_fname)
                entries.append(
                    {
                        "feature": display,
                        "raw_feature": raw_fname,
                        "group": group,
                        "weight": round(float(combined[local_i]), 5),
                        "ad_weight": round(float(ad_contribs[local_i]), 5),
                        "polarity_weight": round(float(pol_contribs[local_i]), 5),
                        "value": round(float(nz_vals[local_i]), 5),
                    }
                )

            top_combined = sorted(entries, key=lambda d: d["weight"], reverse=True)[:top_k]
            top_word = sorted(
                [e for e in entries if e["group"] == "word"],
                key=lambda d: d["weight"],
                reverse=True,
            )[:top_k]
            top_ad = sorted(entries, key=lambda d: d["ad_weight"], reverse=True)[:top_k]
            top_pol = sorted(entries, key=lambda d: d["polarity_weight"], reverse=True)[:top_k]

            explanations[aspect] = {
                "label": label,
                "label_id": pred_id,
                "confidence": conf,
                "threshold": float(self.thresholds_[a_idx]),
                "top_features": top_combined,
                "top_word_features": top_word,
                "top_ad_features": top_ad,
                "top_polarity_features": top_pol,
            }

        return {
            "text": text,
            "model_type": self.model_type,
            "text_field": self.text_field,
            "predictions": predictions_dict,
            "detected_aspects": detected_aspects,
            "explanations": explanations,
        }

    def get_metadata(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary of model configuration & thresholds."""
        n_features = (
            int(len(self.feature_names_)) if self.feature_names_ is not None else None
        )
        return {
            "model_type": self.model_type,
            "aspects": list(self.aspects),
            "text_field": self.text_field,
            "n_features": n_features,
            "hyperparams": {
                "C_ad": self.C_ad,
                "C_pol": self.C_pol,
                "ad_class_weight": self.ad_class_weight,
                "pol_class_weight": self.pol_class_weight,
                "direct_class_weight": self.direct_class_weight,
                "calibration_cv": self.calibration_cv,
                "random_state": self.random_state,
            },
            "feature_config": {
                "use_word_ngram": self.use_word_ngram,
                "use_char_ngram": self.use_char_ngram,
                "use_lexicon": self.use_lexicon,
                "max_word_features": self.max_word_features,
                "max_char_features": self.max_char_features,
                "word_min_df": self.word_min_df,
                "char_min_df": self.char_min_df,
                "lexicon_weight": self.lexicon_weight,
            },
            "thresholds": {
                aspect: round(float(self.thresholds_[i]), 4)
                for i, aspect in enumerate(self.aspects)
            },
        }

    def save(self, save_dir: Union[str, Path]) -> Path:
        """Persist the fitted model via ``joblib`` plus human-readable ``metadata.json``."""
        target_dir = Path(save_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        model_path = target_dir / "model.joblib"
        joblib.dump(self, model_path, compress=3)

        meta_path = target_dir / "metadata.json"
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(self.get_metadata(), f, ensure_ascii=False, indent=2)

        return target_dir

    @classmethod
    def load(cls, load_path: Union[str, Path]) -> "ClassicalABSAModel":
        """Load a saved ``ClassicalABSAModel`` from a checkpoint directory or ``.joblib`` file."""
        path = Path(load_path)
        model_file = path / "model.joblib" if path.is_dir() else path
        if not model_file.exists():
            raise FileNotFoundError(f"Classical model checkpoint not found: {model_file}")
        model = joblib.load(model_file)
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(model).__name__}")
        return model

    # Cross-tier API aliases matching BiLSTM and Transformer checkpoints
    def save_checkpoint(self, save_dir: Union[str, Path]) -> Path:
        return self.save(save_dir)

    @classmethod
    def load_checkpoint(
        cls, load_path: Union[str, Path], device: Optional[str] = None
    ) -> "ClassicalABSAModel":
        del device  # CPU-only classical model; parameter accepted for uniform API
        return cls.load(load_path)
