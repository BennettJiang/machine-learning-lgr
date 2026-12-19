"""LASSO / Ridge Logistic Regression with Hold-out + K-fold CV (one hyperparameter: C).

流程依照助教課程 `Titanic_LGR_HoldOut_CV_手動調整版.ipynb`：
- 前處理：Pclass 轉類別、one-hot；缺值以「中位數」補（在每折內只用該折 Training 計算）。
- 外層 Hold-out：固定 outer_seed，保留 20% 作為最終 Test。
- 內層 3-fold CV：只在 80% Training 中進行；中位數補值與 Min-Max 縮放都在每折內 fit，避免資料洩漏。
- 選參數：平均 Validation ACC 較高者優先；相同時取標準差較小者。
- 以最佳 C 在完整 Training 重新訓練，最後才用 Test 評估。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

NUM_COLS = ["Age", "SibSp", "Parch", "Fare"]
CAT_COLS = ["Pclass", "Sex", "Embarked"]
TARGET = "Survived"
KINDS = ("lasso", "ridge")

_SKLEARN_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Pclass 視為類別、one-hot，回傳 (x, y)。

    數值欄的缺值「保留」，之後由 `impute_scale_fit_transform` 以 Training 的中位數補，
    避免用到 Validation / Test 的資訊。
    """
    df = df.copy()
    df["Pclass"] = df["Pclass"].astype(str)
    dummied = pd.get_dummies(df, columns=[*CAT_COLS, TARGET], dtype="int")
    x = dummied.drop([f"{TARGET}_no", f"{TARGET}_yes"], axis=1).copy()
    y = dummied[f"{TARGET}_yes"].copy()
    return x, y


def holdout_split(x, y, outer_seed: int, test_size: float = 0.2):
    """外層 Hold-out（與課程相同：未分層，random_state=outer_seed）。"""
    return train_test_split(x, y, test_size=test_size, random_state=outer_seed)


def make_lgr(kind: str, C: float, random_state: int = 4) -> LogisticRegression:
    """建立 LASSO (L1) 或 Ridge (L2) 邏輯斯迴歸，solver 統一用 saga。

    scikit-learn >= 1.8 已棄用 `penalty`，改用 l1_ratio=1 (L1) / 0 (L2)；
    課程指定的 1.6.1 則仍需要 `penalty`。兩者模型完全相同。
    """
    if kind not in KINDS:
        raise ValueError(f"kind 必須是 {KINDS}，收到 {kind!r}")
    common = dict(C=C, solver="saga", max_iter=10000, random_state=random_state)
    if _SKLEARN_VERSION >= (1, 8):
        return LogisticRegression(l1_ratio=1.0 if kind == "lasso" else 0.0, **common)
    return LogisticRegression(penalty="l1" if kind == "lasso" else "l2", **common)


def impute_scale_fit_transform(x_fit: pd.DataFrame, x_apply: pd.DataFrame | None = None):
    """只用 x_fit 計算中位數與 Min-Max 範圍，再套到 x_apply（只處理數值欄）。

    回傳 (x_fit 處理後, x_apply 處理後)；x_apply 為 None 時第二個回傳值為 None。
    """
    x_fit = x_fit.copy()
    medians = x_fit[NUM_COLS].median()
    x_fit[NUM_COLS] = x_fit[NUM_COLS].fillna(medians)
    scaler = MinMaxScaler()
    x_fit[NUM_COLS] = scaler.fit_transform(x_fit[NUM_COLS])
    if x_apply is None:
        return x_fit, None
    x_apply = x_apply.copy()
    x_apply[NUM_COLS] = scaler.transform(x_apply[NUM_COLS].fillna(medians))
    return x_fit, x_apply


def cv_fold_acc(x_train, y_train, kind: str, C: float, inner_seed: int, n_splits: int = 3):
    """在 Training 內做 K-fold CV，回傳每折 Validation ACC（list）。"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=inner_seed)
    accs = []
    for train_idx, valid_idx in kf.split(x_train):
        x_tr, x_va = impute_scale_fit_transform(x_train.iloc[train_idx], x_train.iloc[valid_idx])
        model = make_lgr(kind, C).fit(x_tr, y_train.iloc[train_idx])
        accs.append(accuracy_score(y_train.iloc[valid_idx], model.predict(x_va)))
    return accs


def tune_c(x_train, y_train, kind: str, c_grid, inner_seeds, n_splits: int = 3) -> pd.DataFrame:
    """對每個 C × inner_seed 跑 CV，回傳長表（每列一個 C、seed）。"""
    rows = []
    for C in c_grid:
        for seed in inner_seeds:
            accs = cv_fold_acc(x_train, y_train, kind, C, seed, n_splits)
            row = {"kind": kind, "C": C, "inner_seed": seed}
            row.update({f"fold{i}_acc": a for i, a in enumerate(accs)})
            row["cv_mean"] = float(np.mean(accs))
            row["cv_std"] = float(np.std(accs, ddof=0))
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_by_c(results: pd.DataFrame) -> pd.DataFrame:
    """把 3 個 inner_seed 的結果合併：每個 C 的平均 CV ACC 與 seed 間標準差。"""
    return (
        results.groupby(["kind", "C"], as_index=False)
        .agg(mean_acc=("cv_mean", "mean"), seed_std=("cv_mean", "std"),
             mean_fold_std=("cv_std", "mean"))
        .sort_values(["kind", "C"])
        .reset_index(drop=True)
    )


def select_best_c(summary: pd.DataFrame, kind: str) -> float:
    """平均 ACC 最高優先；相同時取 seed 間標準差較小者；仍相同取較小 C（懲罰較強、較簡單）。"""
    s = summary[summary["kind"] == kind].copy()
    s["_acc"] = s["mean_acc"].round(10)
    s = s.sort_values(["_acc", "seed_std", "C"], ascending=[False, True, True])
    return float(s.iloc[0]["C"])


@dataclass
class Metrics:
    acc: float
    error: float
    f1: float
    precision: float
    sensitivity: float
    specificity: float
    auc: float
    youden_threshold: float
    confusion: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    youden_index: int

    def report(self, split: str = "test") -> dict:
        """作業指定的 7 個績效指標（單位 %，依指定順序）。

        錯誤率在 Test 稱「測試錯誤率」、在 Train 稱「訓練錯誤率」。
        """
        error_name = "測試錯誤率" if split == "test" else "訓練錯誤率"
        return {
            "ACC 準確率": self.acc * 100,
            error_name: self.error * 100,
            "F1": self.f1 * 100,
            "精確率": self.precision * 100,
            "敏感度 / 召回率": self.sensitivity * 100,
            "特異度": self.specificity * 100,
            "ROC AUC": self.auc * 100,
        }


def evaluate(model, x, y) -> Metrics:
    """課程使用的指標；分類指標都用 predict()（門檻 0.5），Youden's J 只作觀察。"""
    pred = model.predict(x)
    proba = model.predict_proba(x)[:, 1]
    fpr, tpr, thr = roc_curve(y, proba)
    j_idx = int((tpr - fpr).argmax())
    acc = accuracy_score(y, pred)
    return Metrics(
        acc=acc,
        error=1 - acc,
        f1=f1_score(y, pred, zero_division=0),
        precision=precision_score(y, pred, zero_division=0),
        sensitivity=recall_score(y, pred, pos_label=1, zero_division=0),
        specificity=recall_score(y, pred, pos_label=0, zero_division=0),
        auc=roc_auc_score(y, proba),
        youden_threshold=float(thr[j_idx]),
        confusion=confusion_matrix(y, pred),
        fpr=fpr,
        tpr=tpr,
        youden_index=j_idx,
    )


def fit_final(x_train, y_train, x_test, kind: str, C: float):
    """用完整 Training 決定中位數與縮放範圍並重新訓練。

    回傳 (model, x_train_scaled, x_test_scaled)。
    """
    x_tr, x_te = impute_scale_fit_transform(x_train, x_test)
    model = make_lgr(kind, C).fit(x_tr, y_train)
    return model, x_tr, x_te


def coef_path(x_train, y_train, kind: str, c_grid) -> pd.DataFrame:
    """在完整 Training 上，不同 C 的係數（觀察 L1 讓係數變 0、L2 只縮小）。"""
    x_tr, _ = impute_scale_fit_transform(x_train)
    rows = {C: make_lgr(kind, C).fit(x_tr, y_train).coef_.ravel() for C in c_grid}
    return pd.DataFrame(rows, index=x_tr.columns).T.rename_axis("C")
