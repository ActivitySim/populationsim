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


def _single_zone_inputs():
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
    return incidence_table, float_weights, control_spec, control_totals


def test_integerizer_whole_households():
    example_dir = Path(__file__).parent.parent / "examples"
    inject.add_injectable("configs_dir", example_dir / "example_test" / "configs")
    incidence_table, float_weights, control_spec, control_totals = (
        _single_zone_inputs()
    )
    config.override_setting("USE_CVXPY", False)
    config.override_setting("INTEGERIZE_WHOLE_HOUSEHOLDS", True)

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
    # every household is rounded down or up from its float weight
    floor = float_weights.astype(int)
    assert ((integerized_weights - floor).isin([0, 1])).all()


def test_integerizer_whole_households_rejects_cvxpy():
    example_dir = Path(__file__).parent.parent / "examples"
    inject.add_injectable("configs_dir", example_dir / "example_test" / "configs")
    incidence_table, float_weights, control_spec, control_totals = (
        _single_zone_inputs()
    )
    config.override_setting("USE_CVXPY", True)
    config.override_setting("INTEGERIZE_WHOLE_HOUSEHOLDS", True)

    with pytest.raises(ValueError, match="OR-Tools integerizer only"):
        do_integerizing(
            trace_label="label",
            control_spec=control_spec,
            control_totals=control_totals,
            incidence_table=incidence_table,
            float_weights=float_weights,
            total_hh_control_col="num_hh",
        )
