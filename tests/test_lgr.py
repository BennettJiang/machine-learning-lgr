import numpy as np
import pandas as pd
import pytest

from ml_lgr.lgr import (
    NUM_COLS,
    cv_fold_acc,
    impute_scale_fit_transform,
    make_lgr,
    preprocess,
    select_best_c,
    summarize_by_c,
    tune_c,
)


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({
        "Pclass": rng.integers(1, 4, n),
        "Sex": rng.choice(["male", "female"], n),
        "Age": rng.uniform(1, 80, n),
        "SibSp": rng.integers(0, 4, n),
        "Parch": rng.integers(0, 3, n),
        "Fare": rng.uniform(5, 200, n),
        "Embarked": rng.choice(["S", "C", "Q"], n),
    })
    df["Survived"] = np.where(df.Sex == "female", "yes", "no")
    df.loc[:4, "Age"] = np.nan
    return df


def test_preprocess_keeps_rows_and_encodes(toy):
    x, y = preprocess(toy)
    assert len(x) == len(toy)
    assert x["Age"].isna().sum() == 5
    assert {"Pclass_1", "Sex_female", "Embarked_S", *NUM_COLS} <= set(x.columns)
    assert not any(c.startswith("Survived") for c in x.columns)
    assert set(y.unique()) <= {0, 1}


def test_impute_uses_fit_median_only(toy):
    x, _ = preprocess(toy)
    fit, apply = x.iloc[60:], x.iloc[:60]  # NaNs are in rows 0-4 (apply side)
    _, out = impute_scale_fit_transform(fit, apply)
    assert not out[NUM_COLS].isna().any().any()
    fit_median = fit["Age"].median()
    expected = (fit_median - fit["Age"].min()) / (fit["Age"].max() - fit["Age"].min())
    assert np.allclose(out["Age"].iloc[:5], expected)


def _xy(toy):
    x, y = preprocess(toy)
    x, _ = impute_scale_fit_transform(x)
    return x, y


def test_lasso_zeroes_coefs_ridge_does_not(toy):
    x, y = _xy(toy)
    lasso = make_lgr("lasso", 0.05).fit(x, y)
    ridge = make_lgr("ridge", 0.05).fit(x, y)
    assert (lasso.coef_ == 0).sum() > 0
    assert (ridge.coef_ == 0).sum() == 0


def test_cv_and_selection(toy):
    x, y = preprocess(toy)
    accs = cv_fold_acc(x, y, "ridge", 1, inner_seed=6)
    assert len(accs) == 3 and all(0 <= a <= 1 for a in accs)
    res = tune_c(x, y, "lasso", [0.001, 1], [6, 60])
    assert len(res) == 4
    summ = summarize_by_c(res)
    assert select_best_c(summ, "lasso") == 1.0  # C=0.001 → all zero coefs, majority class


def test_bad_kind():
    with pytest.raises(ValueError):
        make_lgr("elasticnet", 1)
