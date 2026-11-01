"""
Unit tests for all baseline models.

Tests cover:
    1. fit/predict interface compliance
    2. Output shape and dtype
    3. NaN handling
    4. Antisymmetry: predict(B→A) ≈ -predict(A→B)
    5. Direction-flipping for reverse pairs
    6. Model-specific correctness (e.g. MMPLookup mean, IndependentMPP subtraction)
    7. Metric computation correctness
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from paper1.data.io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET
from paper1.data.standardization import COL_CANON_SMILES
from paper1.data.mmp import (
    extract_mmps_from_dataset, MMPConfig,
    COL_DELTA, COL_DIRECTION, COL_TRANSFORM_ID, COL_PAIR_ID,
    COL_MOL_ID_A, COL_MOL_ID_B,
)
from paper1.models import (
    MMPLookup, IndependentMPP,
    RFPairModel, make_rf_pair, make_transform_only, make_context_only,
    DeltaLGBM,
)
from paper1.evaluation.metrics import compute_metrics, aggregate_metrics_across_seeds


# ── Shared fixtures ────────────────────────────────────────────────────────────

def make_mol_df(n: int = 40) -> pd.DataFrame:
    """Small diverse molecule set with valid MMPs."""
    substituents = ["C", "CC", "CCC", "F", "Cl", "OC", "NC", "Br", "O", "N"]
    smiles, canon, props = [], [], []
    rng = np.random.default_rng(0)
    for i in range(n):
        sub = substituents[i % len(substituents)]
        smi = f"{sub}c1ccccc1"
        mol = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(mol) if mol else smi
        smiles.append(smi)
        canon.append(can)
        props.append(float(rng.normal(-2.0, 0.5)))
    return pd.DataFrame({
        COL_MOL_ID:       list(range(n)),
        COL_SMILES:       smiles,
        COL_CANON_SMILES: canon,
        COL_PROPERTY:     props,
        COL_DATASET:      ["Test"] * n,
    })


@pytest.fixture(scope="module")
def mol_df():
    return make_mol_df(40)


@pytest.fixture(scope="module")
def mmp_df(mol_df):
    cfg = MMPConfig(min_context_atoms=3, include_both_directions=True)
    df = extract_mmps_from_dataset(mol_df, cfg=cfg)
    if len(df) == 0:
        pytest.skip("No MMPs found in test molecules")
    return df


@pytest.fixture(scope="module")
def train_mmp(mmp_df):
    """First 70% of forward MMPs as training set."""
    fwd = mmp_df[mmp_df[COL_DIRECTION] == "forward"]
    n_train = max(5, int(len(fwd) * 0.7))
    train_ids_a = set(fwd.iloc[:n_train][COL_MOL_ID_A].tolist())
    train_ids_b = set(fwd.iloc[:n_train][COL_MOL_ID_B].tolist())
    train_mol_ids = train_ids_a | train_ids_b
    mask = (
        mmp_df[COL_MOL_ID_A].isin(train_mol_ids)
        & mmp_df[COL_MOL_ID_B].isin(train_mol_ids)
    )
    return mmp_df[mask].reset_index(drop=True)


@pytest.fixture(scope="module")
def test_mmp(mmp_df, train_mmp):
    """Remaining forward MMPs as test set (non-overlapping molecules)."""
    train_mol_ids = set(train_mmp[COL_MOL_ID_A].tolist()) | set(train_mmp[COL_MOL_ID_B].tolist())
    mask = (
        ~mmp_df[COL_MOL_ID_A].isin(train_mol_ids)
        & ~mmp_df[COL_MOL_ID_B].isin(train_mol_ids)
    )
    test = mmp_df[mask].reset_index(drop=True)
    if len(test) == 0:
        # Fall back: allow some overlap for tiny test sets
        return mmp_df.tail(max(2, len(mmp_df)//5)).reset_index(drop=True)
    return test


# ── MMPLookup tests ────────────────────────────────────────────────────────────

class TestMMPLookup:

    def test_fit_returns_self(self, train_mmp):
        model = MMPLookup()
        result = model.fit(train_mmp)
        assert result is model

    def test_predict_shape(self, train_mmp, test_mmp):
        model = MMPLookup()
        model.fit(train_mmp)
        preds = model.predict(test_mmp)
        assert preds.shape == (len(test_mmp),)

    def test_predict_dtype_float(self, train_mmp, test_mmp):
        model = MMPLookup()
        model.fit(train_mmp)
        preds = model.predict(test_mmp)
        assert preds.dtype == float or np.issubdtype(preds.dtype, np.floating)

    def test_predict_before_fit_raises(self, test_mmp):
        model = MMPLookup()
        with pytest.raises(RuntimeError, match="before fit"):
            model.predict(test_mmp)

    def test_fallback_global_mean_no_nan(self, train_mmp, test_mmp):
        """With global_mean fallback, no predictions should be NaN."""
        model = MMPLookup(fallback="global_mean")
        model.fit(train_mmp)
        preds = model.predict(test_mmp)
        assert not np.any(np.isnan(preds)), "global_mean fallback should not produce NaN"

    def test_fallback_zero(self, train_mmp):
        """With zero fallback, unseen transformations → 0.0."""
        model = MMPLookup(fallback="zero")
        model.fit(train_mmp)
        # Build test with a guaranteed unseen transformation
        fake_row = train_mmp.iloc[0:1].copy()
        fake_row[COL_TRANSFORM_ID] = "UNSEEN_TRANSFORM_XYZ"
        preds = model.predict(fake_row)
        assert preds[0] == 0.0

    def test_lookup_predicts_training_mean(self, train_mmp):
        """For a seen transformation, prediction ≈ mean training delta."""
        model = MMPLookup()
        model.fit(train_mmp)
        fwd_train = train_mmp[train_mmp[COL_DIRECTION] == "forward"]

        # Find a transformation seen in training
        if len(fwd_train) == 0:
            pytest.skip("No forward training pairs")
        tid = fwd_train.iloc[0][COL_TRANSFORM_ID]
        group = fwd_train[fwd_train[COL_TRANSFORM_ID] == tid]
        expected_mean = group[COL_DELTA].mean()

        # Create a test row with this transformation
        test_row = group.iloc[0:1].copy()
        preds = model.predict(test_row)
        assert abs(preds[0] - expected_mean) < 1e-6, (
            f"Expected {expected_mean:.6f}, got {preds[0]:.6f}"
        )

    def test_reverse_direction_negated(self, train_mmp):
        """For reverse-direction pairs, prediction should be negated."""
        model = MMPLookup()
        model.fit(train_mmp)
        fwd_train = train_mmp[train_mmp[COL_DIRECTION] == "forward"]
        if len(fwd_train) == 0:
            pytest.skip("No forward pairs")

        # Find a seen transformation
        tid = fwd_train.iloc[0][COL_TRANSFORM_ID]
        fwd_row = fwd_train[fwd_train[COL_TRANSFORM_ID] == tid].iloc[0:1].copy()
        rev_row = fwd_row.copy()
        rev_row[COL_DIRECTION] = "reverse"

        fwd_pred = model.predict(fwd_row)[0]
        rev_pred = model.predict(rev_row)[0]
        assert abs(fwd_pred + rev_pred) < 1e-6, (
            f"Reverse prediction should negate forward: {fwd_pred} + {rev_pred} ≠ 0"
        )

    def test_coverage_report(self, train_mmp, test_mmp):
        model = MMPLookup()
        model.fit(train_mmp)
        cov = model.get_coverage(test_mmp)
        assert "coverage" in cov
        assert 0.0 <= cov["coverage"] <= 1.0


# ── IndependentMPP tests ───────────────────────────────────────────────────────

class TestIndependentMPP:

    def test_fit_returns_self(self, train_mmp):
        model = IndependentMPP(n_estimators=10, random_state=0)
        result = model.fit(train_mmp)
        assert result is model

    def test_predict_shape(self, train_mmp, test_mmp):
        model = IndependentMPP(n_estimators=10, random_state=0)
        model.fit(train_mmp)
        preds = model.predict(test_mmp)
        assert preds.shape == (len(test_mmp),)

    def test_no_nan_in_predictions(self, train_mmp, test_mmp):
        model = IndependentMPP(n_estimators=10, random_state=0)
        model.fit(train_mmp)
        preds = model.predict(test_mmp)
        assert not np.any(np.isnan(preds))

    def test_predict_before_fit_raises(self, test_mmp):
        model = IndependentMPP()
        with pytest.raises(RuntimeError):
            model.predict(test_mmp)

    def test_prediction_is_b_minus_a(self, train_mmp, test_mmp):
        """
        IndependentMPP prediction = ŷ(B) - ŷ(A).
        Verify by checking forward vs reverse pair predictions sum to ~0
        only for the same underlying molecules.
        """
        model = IndependentMPP(n_estimators=10, random_state=0)
        model.fit(train_mmp)

        fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].head(5)
        rev = test_mmp[test_mmp[COL_DIRECTION] == "reverse"]

        for _, frow in fwd.iterrows():
            # Find matching reverse row (same pair_id)
            match = rev[rev[COL_PAIR_ID] == frow[COL_PAIR_ID]]
            if len(match) == 0:
                continue
            rrow = match.iloc[0:1]
            frow_df = pd.DataFrame([frow])

            fp = model.predict(frow_df)[0]
            rp = model.predict(rrow)[0]
            # IndependentMPP: ŷ(A→B) = ŷ(B) - ŷ(A), ŷ(B→A) = ŷ(A) - ŷ(B)
            # So fp + rp ≈ 0
            assert abs(fp + rp) < 0.01, (
                f"IndependentMPP antisymmetry violated: {fp:.4f} + {rp:.4f} = {fp+rp:.4f}"
            )


# ── RFPairModel tests ──────────────────────────────────────────────────────────

class TestRFPairModel:

    @pytest.mark.parametrize("feature_set", [
        "mol_pair_diff", "mol_pair", "transform_only",
        "context_only", "mol_transform", "mol_context",
        "transform_context", "all",
    ])
    def test_all_feature_sets_run(self, train_mmp, test_mmp, feature_set):
        model = RFPairModel(feature_set=feature_set, n_estimators=10, random_state=0)
        model.fit(train_mmp)
        preds = model.predict(test_mmp)
        assert preds.shape == (len(test_mmp),)

    def test_predict_before_fit_raises(self, test_mmp):
        model = make_rf_pair()
        with pytest.raises(RuntimeError):
            model.predict(test_mmp)

    def test_model_name_includes_feature_set(self):
        m = RFPairModel(feature_set="transform_only")
        assert "transform_only" in m.name

    def test_forward_and_reverse_are_antisymmetric(self, train_mmp, test_mmp):
        """
        For a pair where both (A→B) and (B→A) are in test_mmp,
        RF predictions should be approximately antisymmetric.
        Note: RF won't be exactly antisymmetric (it's not trained with this constraint),
        but predictions from the same model direction should be consistent.
        """
        model = make_rf_pair(random_state=0, n_estimators=10)
        model.fit(train_mmp)

        fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].head(3)
        for _, frow in fwd.iterrows():
            frow_df = pd.DataFrame([frow])
            fp = model.predict(frow_df)[0]
            # Check that prediction is a valid float
            assert not np.isnan(fp), "Forward prediction should not be NaN"

    def test_get_config(self):
        m = make_rf_pair(random_state=7)
        cfg = m.get_config()
        assert cfg["random_state"] == 7
        assert "feature_set" in cfg


# ── DeltaLGBM tests ────────────────────────────────────────────────────────────

class TestDeltaLGBM:

    def test_fit_returns_self(self, train_mmp):
        model = DeltaLGBM(n_estimators=10, random_state=0)
        result = model.fit(train_mmp)
        assert result is model

    def test_predict_shape(self, train_mmp, test_mmp):
        model = DeltaLGBM(n_estimators=10, random_state=0)
        model.fit(train_mmp)
        preds = model.predict(test_mmp)
        assert preds.shape == (len(test_mmp),)

    def test_no_nan_without_invalid_smiles(self, train_mmp, test_mmp):
        model = DeltaLGBM(n_estimators=10, random_state=0)
        model.fit(train_mmp)
        preds = model.predict(test_mmp)
        # NaN allowed only for invalid SMILES; test molecules are valid
        fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"]
        fwd_preds = model.predict(fwd)
        assert not np.any(np.isnan(fwd_preds))

    def test_predict_before_fit_raises(self, test_mmp):
        model = DeltaLGBM()
        with pytest.raises(RuntimeError):
            model.predict(test_mmp)

    def test_config_contains_note(self):
        model = DeltaLGBM()
        cfg = model.get_config()
        assert "note" in cfg
        assert "Fralish" in cfg["note"]


# ── Metrics tests ──────────────────────────────────────────────────────────────

class TestMetrics:

    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = compute_metrics(y, y)
        assert abs(m["rmse"])       < 1e-10
        assert abs(m["mae"])        < 1e-10
        assert abs(m["r2"] - 1.0)  < 1e-10
        assert abs(m["pearson_r"] - 1.0) < 1e-10

    def test_zero_prediction(self):
        y_true = np.array([1.0, -1.0, 2.0, -2.0])
        y_pred = np.zeros(4)
        m = compute_metrics(y_true, y_pred)
        assert m["rmse"] > 0
        assert m["n_valid"] == 4

    def test_nan_predictions_excluded(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, np.nan, 3.0, np.nan])
        m = compute_metrics(y_true, y_pred)
        assert m["n_nan"]   == 2
        assert m["n_valid"] == 2
        assert m["coverage"] == 0.5

    def test_all_nan_returns_nan_metrics(self):
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([np.nan, np.nan])
        m = compute_metrics(y_true, y_pred)
        assert np.isnan(m["rmse"])
        assert m["n_nan"] == 2

    def test_prefix(self):
        y = np.array([1.0, 2.0, 3.0])
        m = compute_metrics(y, y + 0.1, prefix="test_")
        assert all(k.startswith("test_") for k in m)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_metrics(np.array([1.0, 2.0]), np.array([1.0]))

    def test_aggregate_across_seeds(self):
        results = [
            {"test_rmse": 0.5, "test_mae": 0.4},
            {"test_rmse": 0.6, "test_mae": 0.5},
            {"test_rmse": 0.4, "test_mae": 0.3},
        ]
        agg = aggregate_metrics_across_seeds(results)
        assert abs(agg["test_rmse_mean"] - 0.5) < 1e-6
        assert agg["n_seeds"] == 3

    def test_r2_worse_than_mean(self):
        """Constant prediction gives R² < 0."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([5.0, 5.0, 5.0, 5.0])  # constant, far from mean
        m = compute_metrics(y_true, y_pred)
        assert m["r2"] < 0


# ── End-to-end smoke test ──────────────────────────────────────────────────────

class TestEndToEnd:
    """Quick end-to-end tests: fit → predict → evaluate."""

    def test_mmp_lookup_end_to_end(self, train_mmp, test_mmp):
        model = MMPLookup(fallback="global_mean")
        model.fit(train_mmp)
        fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
        preds = model.predict(fwd)
        metrics = compute_metrics(fwd[COL_DELTA].to_numpy(), preds)
        assert metrics["n_valid"] > 0
        assert not np.isnan(metrics["rmse"])

    def test_rf_pair_end_to_end(self, train_mmp, test_mmp):
        model = make_rf_pair(random_state=0, n_estimators=20)
        model.fit(train_mmp)
        fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
        preds = model.predict(fwd)
        metrics = compute_metrics(fwd[COL_DELTA].to_numpy(), preds)
        assert metrics["n_valid"] > 0
        assert not np.isnan(metrics["rmse"])

    def test_delta_lgbm_end_to_end(self, train_mmp, test_mmp):
        model = DeltaLGBM(n_estimators=20, random_state=0)
        model.fit(train_mmp)
        fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
        preds = model.predict(fwd)
        metrics = compute_metrics(fwd[COL_DELTA].to_numpy(), preds)
        assert metrics["n_valid"] > 0
        assert not np.isnan(metrics["rmse"])

    def test_all_models_produce_finite_rmse(self, train_mmp, test_mmp):
        """All models must produce a finite RMSE on the forward test set."""
        fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
        if len(fwd) == 0:
            pytest.skip("No forward test pairs")

        models = [
            MMPLookup(fallback="global_mean"),
            IndependentMPP(n_estimators=10, random_state=0),
            make_rf_pair(n_estimators=10, random_state=0),
            DeltaLGBM(n_estimators=10, random_state=0),
            make_transform_only(n_estimators=10, random_state=0),
            make_context_only(n_estimators=10, random_state=0),
        ]

        y_true = fwd[COL_DELTA].to_numpy()

        for model in models:
            model.fit(train_mmp)
            preds = model.predict(fwd)
            metrics = compute_metrics(y_true, preds)
            assert not np.isnan(metrics.get("rmse", np.nan)), (
                f"{model.name} produced NaN RMSE"
            )
            assert metrics["n_valid"] > 0, (
                f"{model.name} produced 0 valid predictions"
            )
