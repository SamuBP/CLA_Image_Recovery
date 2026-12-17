import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

# Resolve project imports from the repository root when run as a script.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.images import energy_rank, load_gray_square, spectrum_oracle
from src.masks import make_mask, split_mask
from src.metrics import evaluate_reconstruction, evaluate_relative_error
from src.baselines import make_baseline
from src.als import als, solve_factor
from src.experiments import prepare_experiment, run_candidate, summarize_result


def test_load_gray_square():
    """
    Verifies center cropping, grayscale conversion, resizing, and normalization.
    """
    pixels = np.array([[[0, 0, 0], [255, 0, 0], [255, 255, 255]]], dtype=np.uint8)

    with BytesIO() as image_file:
        Image.fromarray(pixels).save(image_file, format="PNG")
        image_file.seek(0)
        A = load_gray_square(image_file, n=2)

    # The center red pixel has grayscale intensity 76 before normalization.
    assert A.dtype == np.float64
    np.testing.assert_array_equal(A, np.full((2, 2), 76.0 / 255.0))


def test_spectrum_oracle_and_energy_rank():
    """
    Verifies spectral quantities on a diagonal matrix with known singular values.
    """
    A = np.diag([4.0, 3.0, 0.0])
    s, oracle_relerr = spectrum_oracle(A)

    np.testing.assert_allclose(s, [4.0, 3.0, 0.0])
    np.testing.assert_allclose(oracle_relerr, [3.0 / 5.0, 0.0, 0.0])

    # The first singular value captures 16/25 of the total energy.
    assert energy_rank(s, threshold=0.64) == 1
    assert energy_rank(s, threshold=0.65) == 2


def test_make_mask():
    """
    Verifies reproducibility and geometry of the supported sampling masks.
    """
    n = 6
    seed = 42
    masks = {}

    for kind in ("random", "block", "rows", "columns", "biased"):
        p = 0.75 if kind == "block" else 0.5
        mask = make_mask(kind, n, p, np.random.default_rng(seed))
        repeated = make_mask(kind, n, p, np.random.default_rng(seed))

        assert mask.shape == (n, n)
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask, repeated)
        masks[kind] = mask

    # Bernoulli sampling gives a variable number of observations.
    assert 0 < masks["random"].sum() < n * n

    # The missing pixels form one contiguous 3 x 3 square.
    rows, cols = np.where(~masks["block"])
    assert rows.size == 9
    assert np.ptp(rows) == 2
    assert np.ptp(cols) == 2

    # Three rows or columns are fully observed and three are fully missing.
    np.testing.assert_array_equal(
        np.sort(masks["rows"].sum(axis=1)), [0, 0, 0, n, n, n]
    )
    np.testing.assert_array_equal(
        np.sort(masks["columns"].sum(axis=0)), [0, 0, 0, n, n, n]
    )

    assert masks["biased"].sum() == 18


def test_split_mask():
    """
    Verifies that training and validation form a reproducible partition.
    """
    acquired = np.eye(4, dtype=bool)
    train, validation = split_mask(acquired, 0.5, np.random.default_rng(42))
    train_repeat, validation_repeat = split_mask(
        acquired, 0.5, np.random.default_rng(42)
    )

    assert validation.sum() == 2
    assert not (train & validation).any()
    np.testing.assert_array_equal(train | validation, acquired)
    np.testing.assert_array_equal(train, train_repeat)
    np.testing.assert_array_equal(validation, validation_repeat)


def test_evaluate_reconstruction():
    """
    Verifies the relative errors on training, validation, test, and full image.
    """
    A_clean = np.array([[2.0, 4.0], [6.0, 8.0]])
    A_observed = np.array([[3.0, 5.0], [np.nan, np.nan]])
    X = np.array([[1.0, 2.0], [3.0, 8.0]])

    train = np.array([[True, False], [False, False]])
    validation = np.array([[False, True], [False, False]])
    acquired = train | validation

    metrics = evaluate_reconstruction(A_clean, A_observed, X, acquired, train, validation)

    # Training and validation use the acquired values.
    np.testing.assert_allclose(metrics["train_residual"], 2.0 / 3.0)
    np.testing.assert_allclose(metrics["validation_error"], 3.0 / 5.0)

    # Test and global errors use the clean reference.
    np.testing.assert_allclose(metrics["test_error"], 3.0 / 10.0)
    np.testing.assert_allclose(metrics["global_error"], np.sqrt(14.0 / 120.0))


def test_evaluate_relative_error_undefined():
    """
    Verifies the statuses for an empty region and a zero reference norm.
    """
    A = np.zeros((2, 2))
    X = np.ones_like(A)
    empty = np.zeros_like(A, dtype=bool)

    assert evaluate_relative_error(A, X, empty) == (None, "empty_region")
    assert evaluate_relative_error(A, X, ~empty) == (None, "zero_reference_norm")


def test_mean_fill():
    """
    Verifies that mean filling preserves the observed values and fills the gaps.
    """
    A = np.array([[2.0, np.nan], [np.nan, 4.0]])
    omega = np.isfinite(A)

    X = make_baseline("mean", A, omega)

    np.testing.assert_array_equal(X, [[2.0, 3.0], [3.0, 4.0]])


def test_interpolation_fill():
    """
    Verifies linear interpolation inside the convex hull and nearest-neighbor filling outside.
    """
    A = np.full((4, 4), np.nan)

    # Sample the affine plane 1 + row + 2 * column at three corners.
    A[0, 0] = 1.0
    A[0, 3] = 7.0
    A[3, 0] = 4.0
    omega = np.isfinite(A)

    X = make_baseline("interpolation", A, omega)

    np.testing.assert_array_equal(X[omega], A[omega])
    np.testing.assert_allclose(X[1, 1], 4.0)

    # The closest observation to (1, 3) is at (0, 3).
    assert X[1, 3] == 7.0


def test_solve_factor():
    """
    Verifies the regularized least-squares update on two small systems.
    """
    A = np.array([[6.0, np.nan], [4.0, 2.0]])
    omega = np.isfinite(A)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])

    updated = solve_factor(A, omega, F, lam=1.0)

    # The first row uses one observation and the second uses both.
    expected = np.array([[2.0, 2.0], [6.0 / 5.0, 8.0 / 5.0]])
    np.testing.assert_allclose(updated, expected)


def test_als_rank_one_recovery():
    """
    Verifies recovery of missing entries in a rank-one matrix.
    """
    A = np.ones((4, 4))
    omega = ~np.eye(4, dtype=bool)

    X, _ = als(A, omega, rank=1, lam=1e-4, max_iter=10)

    np.testing.assert_allclose(X[~omega], A[~omega], rtol=0.0, atol=1e-3)


def test_als_unobserved_entries():
    """
    Verifies that unobserved values do not affect the fit and empty lines are zero.
    """
    omega = np.ones((3, 3), dtype=bool)
    omega[-1, :] = False
    omega[:, -1] = False

    A = np.where(omega, 1.0, np.nan)
    B = np.where(omega, 1.0, 100.0)

    X, history = als(A, omega, rank=1, max_iter=5)
    X_changed, history_changed = als(B, omega, rank=1, max_iter=5)

    np.testing.assert_array_equal(X, X_changed)
    assert history == history_changed
    np.testing.assert_array_equal(X[-1, :], np.zeros(3))
    np.testing.assert_array_equal(X[:, -1], np.zeros(3))


def test_als_stopping():
    """
    Verifies the stopping reasons and the final recorded training residual.
    """
    A = np.ones((2, 2))
    omega = np.ones_like(A, dtype=bool)

    X, converged = als(A, omega, rank=1, max_iter=3, tol=1e-2)
    _, stagnated = als(A, omega, rank=1, max_iter=3, tol=0.0, tol_change=1.0)
    _, capped = als(A, omega, rank=1, max_iter=1, tol=0.0)

    assert converged["stop_reason"] == "converged"
    assert stagnated["stop_reason"] == "stagnated"
    assert capped["stop_reason"] == "max_iter"
    assert len(converged["residual"]) == 1
    assert len(stagnated["residual"]) == 2
    assert len(capped["residual"]) == 1

    # All four entries are observed and the reference Frobenius norm is 2.
    expected_residual = np.linalg.norm(A - X) / 2.0
    np.testing.assert_allclose(converged["residual"][-1], expected_residual)


def test_experiment_protocol():
    """
    Verifies that training, validation, and test pixels are used independently.
    """
    A_clean = np.full((4, 4), 0.5)
    config = {
        "image_path": "synthetic.png",
        "n": 4,
        "mask_kind": "block",
        "p_requested": 0.75,
        "sigma": 0.02,
        "mask_seed": 1,
        "split_seed": 2,
        "noise_seed": 3,
    }

    with patch("src.experiments.load_gray_square", return_value=A_clean):
        experiment = prepare_experiment(config)

    acquired = experiment["acquired"]
    train = experiment["train"]
    validation = experiment["validation"]
    test = ~acquired

    # Only training observations are exposed to the solver.
    assert not (train & validation).any()
    np.testing.assert_array_equal(train | validation, acquired)
    assert np.isnan(experiment["A_observed"][test]).all()
    np.testing.assert_array_equal(
        experiment["A_train"], np.where(train, experiment["A_observed"], 0.0)
    )

    parameters = {"rank": 1, "max_iter": 5}
    candidate = run_candidate(
        experiment, "als", parameters, track_validation_history=True
    )
    result = summarize_result(experiment, candidate)

    # Change the acquired values on validation pixels only.
    changed_observed = experiment["A_observed"].copy()
    changed_observed[validation] += 1.0
    validation_experiment = dict(experiment, A_observed=changed_observed)

    # Change the clean reference on test pixels only.
    changed_clean = A_clean.copy()
    changed_clean[test] += 1.0
    test_experiment = dict(experiment, A_clean=changed_clean)

    for changed_experiment, changed_metric, unchanged_metric in (
        (validation_experiment, "validation_error", "test_error"),
        (test_experiment, "test_error", "validation_error"),
    ):
        changed = run_candidate(
            changed_experiment, "als", parameters, track_validation_history=True
        )
        changed_result = summarize_result(changed_experiment, changed)

        np.testing.assert_array_equal(changed["X"], candidate["X"])
        assert changed["history"]["residual"] == candidate["history"]["residual"]
        assert changed["stop_reason"] == candidate["stop_reason"]
        assert changed_result[changed_metric] != result[changed_metric]
        assert changed_result[unchanged_metric] == result[unchanged_metric]

    validation_history = candidate["history"]["validation_error"]
    assert len(validation_history) == candidate["iterations"]
    assert validation_history[-1] == candidate["validation_error"]


if __name__ == "__main__":
    test_load_gray_square()
    test_spectrum_oracle_and_energy_rank()

    test_make_mask()
    test_split_mask()

    test_evaluate_reconstruction()
    test_evaluate_relative_error_undefined()

    test_mean_fill()
    test_interpolation_fill()

    test_solve_factor()
    test_als_rank_one_recovery()
    test_als_unobserved_entries()
    test_als_stopping()

    test_experiment_protocol()

    print("All 13 verification tests passed.")
