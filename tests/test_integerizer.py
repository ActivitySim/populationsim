# PopulationSim
# See full license in LICENSE.txt.

import pytest
from pathlib import Path
import pandas as pd

from populationsim.core import inject, config

from populationsim.integerizing import do_integerizing


def teardown_function(func):
    # This test pins `settings` via config.override_setting, which replaces the
    # decorated injectable with a plain dict. clear_cache() does not restore a
    # decorated injectable -- only reinject_decorated_tables() does. Without
    # this teardown every later test in the session inherits this example's
    # settings, including its `geographies` list, and fails for reasons that
    # have nothing to do with what it is testing.
    inject.clear_cache()
    inject.reinject_decorated_tables()


@pytest.mark.parametrize("use_cvpxy", [True, False], ids=["cvxpy", "ortools"])
@pytest.mark.parametrize(
    # None is an explicit opt-out; the integerizers default to 1e-6 on their
    # own (see single_integerizer.py / simul_integerizer.py), so this override
    # is what exercises the disabled path at all.
    "integerizer_quantum", [None, 1e-6], ids=["unquantized", "quantized"]
)
def test_integerizer(use_cvpxy, integerizer_quantum):
    example_dir = Path(__file__).parent.parent / "examples"

    configs_dir = example_dir / "example_test" / "configs"
    inject.add_injectable("configs_dir", configs_dir)

    # rows are elements for which factors are calculated, columns are constraints to be satisfied
    incidence_table = pd.DataFrame(
        {
            "num_hh": [1, 1, 1, 1, 1, 1, 1, 1],
            "hh_1": [1, 1, 1, 0, 0, 0, 0, 0],
            "hh_2": [0, 0, 0, 1, 1, 1, 1, 1],
            "p1": [1, 1, 2, 1, 0, 1, 2, 1],
            "p2": [1, 0, 1, 0, 2, 1, 1, 1],
            "p3": [1, 1, 0, 2, 1, 0, 2, 0],
            "float_weights": [
                1.362893,
                25.658290,
                7.978812,
                27.789651,
                18.451021,
                8.641589,
                1.476104,
                8.641589,
            ],
        }
    )

    control_cols = ["num_hh", "hh_1", "hh_2", "p1", "p2", "p3"]

    control_spec = pd.DataFrame(
        {
            "seed_table": [
                "households",
                "households",
                "households",
                "persons",
                "persons",
                "persons",
            ],
            "target": control_cols,
            "importance": [10000000, 1000, 1000, 1000, 1000, 1000],
        }
    )

    # column totals which the final weighted incidence table sums must satisfy
    control_totals = pd.Series(
        [100, 35, 65, 91, 65, 104], index=control_spec.target.values
    )

    config.override_setting(
        "USE_CVXPY", use_cvpxy  # use ortools integerizer instead of cvxpy
    )
    config.override_setting("INTEGERIZER_QUANTUM", integerizer_quantum)
    integerized_weights, status = do_integerizing(
        trace_label="label",
        control_spec=control_spec,
        control_totals=control_totals,
        incidence_table=incidence_table[control_cols],
        float_weights=incidence_table["float_weights"],
        total_hh_control_col="num_hh",
    )

    print("do_integerizing status", status)
    print("sum", integerized_weights.sum())
    print("do_integerizing integerized_weights\n", integerized_weights)

    assert integerized_weights.sum() == 100

    # exact outcome is variable from version to version of ortools integerizer!
    # ortools cbc
    # assert (integerized_weights.values == [
    #      1, 26, 8, 28, 18, 8, 2, 9,
    # ]).all()


@pytest.mark.parametrize("mip_abs_gap", [None, 0.5], ids=["no_gap", "gap"])
def test_integerizer_highs(mip_abs_gap):
    example_dir = Path(__file__).parent.parent / "examples"
    inject.add_injectable("configs_dir", example_dir / "example_test" / "configs")

    incidence_table = pd.DataFrame(
        {
            "num_hh": [1, 1, 1, 1, 1, 1, 1, 1],
            "hh_1": [1, 1, 1, 0, 0, 0, 0, 0],
            "hh_2": [0, 0, 0, 1, 1, 1, 1, 1],
            "p1": [1, 1, 2, 1, 0, 1, 2, 1],
            "p2": [1, 0, 1, 0, 2, 1, 1, 1],
            "p3": [1, 1, 0, 2, 1, 0, 2, 0],
        }
    )
    float_weights = pd.Series(
        [1.362893, 25.658290, 7.978812, 27.789651, 18.451021, 8.641589, 1.476104, 8.641589]
    )
    control_spec = pd.DataFrame(
        {
            "seed_table": ["households"] * 3 + ["persons"] * 3,
            "target": list(incidence_table.columns),
            "importance": [10000000, 1000, 1000, 1000, 1000, 1000],
        }
    )
    control_totals = pd.Series(
        [100, 35, 65, 91, 65, 104], index=control_spec.target.values
    )

    config.override_setting("USE_CVXPY", False)
    config.override_setting("INTEGERIZER_SOLVER", "HIGHS")
    config.override_setting("INTEGERIZER_MIP_ABS_GAP", mip_abs_gap)
    integerized_weights, status = do_integerizing(
        trace_label="label",
        control_spec=control_spec,
        control_totals=control_totals,
        incidence_table=incidence_table,
        float_weights=float_weights,
        total_hh_control_col="num_hh",
    )

    assert status in ("OPTIMAL", "FEASIBLE")
    assert integerized_weights.sum() == 100
    floor = float_weights.astype(int)
    assert ((integerized_weights - floor).isin([0, 1])).all()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"solver_name": "GUROBI"}, "must be one of CBC, HIGHS"),
        ({"solver_name": "CBC", "mip_abs_gap": 1.0}, "requires INTEGERIZER_SOLVER: HIGHS"),
        ({"solver_name": "HIGHS", "use_cvxpy": True}, "OR-Tools integerizers only"),
        ({"solver_name": "HIGHS", "mip_abs_gap": -1}, "zero or positive"),
    ],
)
def test_solver_options_rejects_bad_settings(kwargs, message):
    from populationsim.integerizing import lp_ortools

    with pytest.raises(ValueError, match=message):
        lp_ortools.solver_options(**kwargs)


def test_solver_options_defaults_and_case():
    from populationsim.integerizing import lp_ortools

    assert lp_ortools.solver_options() == {"solver_name": "CBC", "mip_abs_gap": None}
    assert lp_ortools.solver_options("highs", 2) == {
        "solver_name": "HIGHS",
        "mip_abs_gap": 2.0,
    }
