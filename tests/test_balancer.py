# PopulationSim
# See full license in LICENSE.txt.

import numpy as np
import pandas as pd
import numpy.testing as npt
import pytest
import time

from populationsim.balancing import ListBalancer, wrappers
from populationsim.balancing.balancers import (
    np_balancer_py,
    np_simul_balancer_py,
)
from populationsim.balancing.balancers_numba import (
    np_balancer_numba,
    np_simul_balancer_numba,
)
from populationsim.balancing.constants import (
    DEFAULT_MAX_ITERATIONS,
    MIN_CONTROL_VALUE,
)


@pytest.mark.parametrize("use_numba", [True, False])
def test_Konduri(use_numba):

    # example from Konduri et al. "Enhanced Synthetic Population Generator..."
    # Journal of the Transportation Research Board, No. 2563

    # rows are elements for which factors are calculated, columns are constraints to be satisfied
    incidence_table = pd.DataFrame(
        {
            "hh_1": [1, 1, 1, 0, 0, 0, 0, 0],
            "hh_2": [0, 0, 0, 1, 1, 1, 1, 1],
            "p1": [1, 1, 2, 1, 0, 1, 2, 1],
            "p2": [1, 0, 1, 0, 2, 1, 1, 1],
            "p3": [1, 1, 0, 2, 1, 0, 2, 0],
        }
    )

    # one weight per row in incidence table
    initial_weights = np.asanyarray([1, 1, 1, 1, 1, 1, 1, 1])

    # column totals which the final weighted incidence table sums must satisfy
    control_totals = [35, 65, 91, 65, 104]

    # one for every column in incidence_table
    control_importance_weights = [100000] * len(control_totals)

    balancer = ListBalancer(
        incidence_table=incidence_table,
        initial_weights=initial_weights,
        control_totals=control_totals,
        control_importance_weights=control_importance_weights,
        lb_weights=0,
        ub_weights=30,
        master_control_index=None,
        max_iterations=DEFAULT_MAX_ITERATIONS,
        use_numba=use_numba,
        numba_precision="float32",
    )

    status, weights, controls = balancer.balance()

    weighted_sum = [
        round((incidence_table.loc[:, c] * weights.final).sum(), 2)
        for c in controls.index
    ]

    published_final_weights = [1.36, 25.66, 7.98, 27.79, 18.45, 8.64, 1.47, 8.64]
    published_weighted_sum = [
        round((incidence_table.loc[:, c] * published_final_weights).sum(), 2)
        for c in controls.index
    ]
    npt.assert_almost_equal(weighted_sum, published_weighted_sum, decimal=1)

    npt.assert_almost_equal(weighted_sum, controls["control"], decimal=1)
    assert status["converged"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_balancer_compare_numba_vs_py(dtype):
    np.random.seed(42)

    sample_count = 1000
    control_count = 100
    iterations = DEFAULT_MAX_ITERATIONS
    status_labs = ("converged", "iter", "delta", "max_gamma_dif")

    incidence = np.random.rand(control_count, sample_count)
    weights_initial = np.ones(sample_count)
    weights_lower_bound = np.full(sample_count, MIN_CONTROL_VALUE)
    weights_upper_bound = np.full(sample_count, 1 / MIN_CONTROL_VALUE)
    controls_constraint = np.random.uniform(1000, 5000, control_count)
    controls_importance = np.random.uniform(0.5, 2.0, control_count)
    master_control_index = -1

    # Warm up Numba to exclude compilation time from the first run
    print("\nWarming up Numba...")
    np_balancer_numba(
        sample_count,
        control_count,
        master_control_index,
        incidence,
        weights_initial,
        weights_lower_bound,
        weights_upper_bound,
        controls_constraint,
        controls_importance,
        2,
    )

    print("Running Numba version...")
    # --- Run Numba version ---
    start_numba = time.perf_counter()
    w_numba, r_numba, s_numba = np_balancer_numba(
        sample_count,
        control_count,
        master_control_index,
        incidence.astype(dtype),
        weights_initial.astype(dtype),
        weights_lower_bound.astype(dtype),
        weights_upper_bound.astype(dtype),
        controls_constraint.astype(dtype),
        controls_importance.astype(dtype),
        iterations,
    )
    duration_numba = time.perf_counter() - start_numba
    s_numba = dict(zip(status_labs, s_numba, strict=True))
    print(
        f"Numba: {duration_numba:.4f}s, Iter: {s_numba['iter']}, Converged: {s_numba['converged']}"
    )

    # --- Run Python version ---
    start_py = time.perf_counter()
    w_py, r_py, s_py = np_balancer_py(
        sample_count,
        control_count,
        master_control_index,
        incidence,
        weights_initial,
        weights_lower_bound,
        weights_upper_bound,
        controls_constraint,
        controls_importance,
        iterations,
    )
    duration_py = time.perf_counter() - start_py
    s_py = dict(zip(status_labs, s_py, strict=True))
    print(
        f"Python: {duration_py:.4f}s, Iter: {s_py['iter']}, Converged: {s_py['converged']}"
    )

    print(f"Speedup: {(duration_py / duration_numba):.2f}x")

    # --- Assertions ---
    assert np.allclose(w_numba, w_py, rtol=1e-4, atol=1e-6), "Weights mismatch"
    assert s_numba["converged"], "Numba version did not converge"
    assert s_py["converged"], "Python version did not converge"
    # assert duration_numba < duration_py * 0.5, "Numba version not at least 2x faster"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_simul_balancer_compare_numba_vs_py(dtype):

    np.random.seed(42)

    sample_count = 100
    control_count = 9
    zone_count = 3
    iterations = DEFAULT_MAX_ITERATIONS
    status_labs = ("converged", "iter", "delta", "max_gamma_dif")

    # Simul data
    incidence = np.random.rand(control_count, sample_count)
    sub_weights = np.random.rand(zone_count, sample_count)
    weights_lower_bound = np.full(sample_count, MIN_CONTROL_VALUE)
    weights_upper_bound = np.full(sample_count, 1 / MIN_CONTROL_VALUE)
    controls_importance = np.random.uniform(0.5, 2.0, control_count)
    sub_controls = np.random.uniform(500, 2000, (zone_count, control_count))
    parent_weights = np.random.uniform(5000, 10000, sample_count)
    parent_controls = np.random.uniform(1000, 5000, control_count)
    master_control_index = -1

    print("\nWarming up Numba...")
    np_simul_balancer_numba(
        sample_count,
        control_count,
        zone_count,
        master_control_index,
        incidence,
        parent_weights,
        weights_lower_bound,
        weights_upper_bound,
        sub_weights,
        parent_controls,
        controls_importance,
        sub_controls,
        2,
    )

    print("Running Numba version...")
    start_numba = time.perf_counter()
    w_numba, r_numba, s_numba = np_simul_balancer_numba(
        sample_count,
        control_count,
        zone_count,
        master_control_index,
        incidence.astype(dtype),
        parent_weights.astype(dtype),
        weights_lower_bound.astype(dtype),
        weights_upper_bound.astype(dtype),
        sub_weights.astype(dtype),
        parent_controls.astype(dtype),
        controls_importance.astype(dtype),
        sub_controls.astype(dtype),
        iterations,
    )
    duration_numba = time.perf_counter() - start_numba
    s_numba = dict(zip(status_labs, s_numba, strict=True))
    print(
        f"Numba: {duration_numba:.4f}s, Iter: {s_numba['iter']}, Converged: {s_numba['converged']}"
    )

    print("Running Python version...")
    start_py = time.perf_counter()
    w_py, r_py, s_py = np_simul_balancer_py(
        sample_count,
        control_count,
        zone_count,
        master_control_index,
        incidence,
        parent_weights,
        weights_lower_bound,
        weights_upper_bound,
        sub_weights,
        parent_controls,
        controls_importance,
        sub_controls,
        iterations,
    )
    duration_py = time.perf_counter() - start_py
    s_py = dict(zip(status_labs, s_py, strict=True))
    print(
        f"Python: {duration_py:.4f}s, Iter: {s_py['iter']}, Converged: {s_py['converged']}"
    )

    print(f"Speedup: {duration_py / duration_numba:.2f}x")

    # --- Assertions ---
    assert np.allclose(w_numba, w_py, rtol=1e-4, atol=1e-6), "Weights mismatch"
    assert s_numba["converged"], "Numba version did not converge"
    assert s_py["converged"], "Python version did not converge"
    # assert duration_numba < duration_py, "Numba version not at least 1x faster"


@pytest.mark.parametrize("use_hard_constraints", [True, False])
def test_hard_constraint_upper_bound_uses_average_expansion(
    monkeypatch, use_hard_constraints
):
    captured = {}

    class CapturingBalancer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def balance(self):
            return None, None, None

    monkeypatch.setattr(wrappers, "ListBalancer", CapturingBalancer)
    monkeypatch.setattr(wrappers, "setting", lambda *_args: DEFAULT_MAX_ITERATIONS)
    monkeypatch.setattr(
        wrappers.inject, "get_table", lambda *_args, **_kwargs: None
    )

    household_count = 100
    initial_weights = pd.Series([1000.0] + [1.0] * (household_count - 1))
    control_totals = pd.Series({"total_hh": 1000.0})
    incidence = pd.DataFrame({"total_hh": np.ones(household_count)})
    control_spec = pd.DataFrame({"target": ["total_hh"], "importance": [1.0]})
    assert wrappers.get_max_household_weight(50, 5100, incidence) == 2550
    assert (
        wrappers.get_max_household_weight(
            50, 5100, pd.DataFrame({"group_size": [40, 60]})
        )
        == 2550
    )

    wrappers.do_balancing(
        control_spec=control_spec,
        total_hh_control_col="total_hh",
        max_expansion_factor=50,
        min_expansion_factor=None,
        absolute_upper_bound=None,
        absolute_lower_bound=None,
        incidence_df=incidence,
        control_totals=control_totals,
        initial_weights=initial_weights,
        use_hard_constraints=use_hard_constraints,
        use_numba=False,
        numba_precision="float64",
        max_household_weight=2550,
    )

    if use_hard_constraints:
        assert captured["ub_weights"].max() == 2550
    else:
        assert captured["ub_weights"].max() > 2550


def test_max_household_weight_uses_global_seed_count(monkeypatch):
    class HouseholdCountTable:
        def to_frame(self):
            return pd.DataFrame({"sample_count": [28]})

    monkeypatch.setattr(wrappers, "setting", lambda *_args: False)
    monkeypatch.setattr(
        wrappers.inject,
        "get_table",
        lambda *_args, **_kwargs: HouseholdCountTable(),
    )

    max_weight = wrappers.get_max_household_weight(
        4,
        1100,
        pd.DataFrame({"total_hh": np.ones(10)}),
    )

    assert max_weight == np.floor(4 * 1100 / 28)


def test_max_household_weight_rounds_up_only_when_floor_is_infeasible(monkeypatch):
    monkeypatch.setattr(wrappers, "setting", lambda *_args: False)
    monkeypatch.setattr(wrappers.inject, "get_table", lambda *_args, **_kwargs: None)
    incidence = pd.DataFrame({"total_hh": np.ones(10)})

    assert wrappers.get_max_household_weight(5, 100, incidence) == 50
    assert wrappers.get_max_household_weight(1, 100, incidence) == 10
    assert wrappers.get_max_household_weight(1, 105, incidence) == 11

    with pytest.raises(RuntimeError, match="cannot meet the total household target"):
        wrappers.get_max_household_weight(0.5, 105, incidence)


def test_stm_factor_five_cap_uses_feasible_floor(monkeypatch):
    class HouseholdCountTable:
        def to_frame(self):
            return pd.DataFrame({"sample_count": [28339]})

    monkeypatch.setattr(wrappers, "setting", lambda *_args: False)
    monkeypatch.setattr(
        wrappers.inject,
        "get_table",
        lambda *_args, **_kwargs: HouseholdCountTable(),
    )

    assert wrappers.get_max_household_weight(5, 2808124, pd.DataFrame()) == 495
