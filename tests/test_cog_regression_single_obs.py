"""fit_linear_cog_regression_multi must not transpose a single observation."""
import numpy as np

from COMIND_transformer.optimizer_cognitive_regression import fit_linear_cog_regression_multi


def test_single_observation_no_clinical_columns():
    a, b = fit_linear_cog_regression_multi(np.zeros((1, 0)), np.array([2.0]), np.array([1.0]), np.array(["p"]))
    assert a.shape == (0,) and np.isclose(b, 3.0)


def test_single_observation_with_clinical_columns():
    a, b = fit_linear_cog_regression_multi(np.array([[0.5, 1.0]]), np.array([2.0]), np.array([1.0]), np.array(["p"]))
    assert a.shape == (2,) and np.isfinite(b)


def test_row_vector_still_transposed():
    cog = np.array([[0.0, 1.0, 2.0]])  # (1, n_obs) legacy layout
    a, b = fit_linear_cog_regression_multi(cog, np.zeros(3), np.zeros(3), np.array(["p", "p", "p"]))
    assert a.shape == (1,)
