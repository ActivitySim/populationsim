# PopulationSim
# See full license in LICENSE.txt.

import pytest
from pathlib import Path
import pandas as pd

from populationsim.core import inject, config

from populationsim.integerizing import (
    do_simul_integerizing,
    do_sequential_integerizing,
)
from populationsim.integerizing.wrappers import (
    cap_coalesced_household_weights,
    cap_household_weights,
)

example_dir = Path(__file__).parent.parent / "examples"
configs_dir = example_dir / "example_test" / "configs"

incidence_df = pd.DataFrame(
    {
        "hh_id": [0, 6, 12, 18, 24, 30],
        "num_hh": [1, 1, 1, 1, 1, 1],
        "hh_size_1": [0, 0, 0, 0, 0, 1],
        "hh_size_2": [0, 0, 0, 0, 1, 0],
        "hh_size_3": [0, 0, 0, 1, 0, 0],
        "hh_size_4_plus": [1, 1, 1, 0, 0, 0],
        "students_by_housing_type": [0, 2, 3, 1, 0, 0],
        "hh_by_type": [0, 1, 1, 1, 1, 1],
        "persons_occ_1": [0, 2, 2, 2, 2, 0],
        "persons_occ_2": [0, 0, 0, 0, 0, 1],
        "persons_occ_3": [10, 2, 3, 1, 0, 0],
    }
).set_index("hh_id")
incidence_df = incidence_df[
    [
        "num_hh",
        "hh_size_1",
        "hh_size_2",
        "hh_size_3",
        "hh_size_4_plus",
        "students_by_housing_type",
        "hh_by_type",
        "persons_occ_1",
        "persons_occ_2",
        "persons_occ_3",
    ]
]

sub_zone_weights = pd.DataFrame(
    {
        "hh_id": [0, 6, 12, 18, 24, 30],
        "TRACT_1": [
            0.0,
            13.9663617613,
            9.97597268661,
            48.9423344608,
            1.3135301063,
            0.838423693168,
        ],
        "TRACT_2": [
            0.0,
            0.0336382387492,
            0.0240273133923,
            0.0576655392034,
            45.6864698937,
            29.1615763068,
        ],
    }
).set_index("hh_id")

sub_controls_df = pd.DataFrame(
    {
        "TRACT": [1, 2],
        "num_hh": [75, 75],
        "hh_size_1": [15, 15],
        "hh_size_2": [24, 24],
        "hh_size_3": [24, 24],
        "hh_size_4_plus": [12, 12],
        "students_by_housing_type": [106, 0],
        "hh_by_type": [75, 75],
    }
).set_index("TRACT")
sub_controls_df = sub_controls_df[
    [
        "num_hh",
        "hh_size_1",
        "hh_size_2",
        "hh_size_3",
        "hh_size_4_plus",
        "students_by_housing_type",
        "hh_by_type",
    ]
]

control_spec = pd.DataFrame(
    {
        "target": [
            "num_hh",
            "hh_size_1",
            "hh_size_2",
            "hh_size_3",
            "hh_size_4_plus",
            "students_by_housing_type",
            "hh_by_type",
            "persons_occ_1",
            "persons_occ_2",
            "persons_occ_3",
        ],
        "geography": [
            "TAZ",
            "TAZ",
            "TAZ",
            "TAZ",
            "TAZ",
            "TAZ",
            "TRACT",
            "DISTRICT",
            "DISTRICT",
            "DISTRICT",
        ],
        "seed_table": [
            "households",
            "households",
            "households",
            "households",
            "households",
            "persons",
            "households",
            "persons",
            "persons",
            "persons",
        ],
        "importance": [1000000000, 1000, 1000, 1000, 1000, 1000, 100, 1000, 100, 100],
    }
)

sub_control_zones = pd.Series(["TRACT_1", "TRACT_2"], index=[1, 2])


@pytest.mark.parametrize(
    "use_cvpxy",
    [True, False],
    ids=["use_cvpxy", "use_ortools"],
)
def test_simul_integerizer(use_cvpxy):
    inject.add_injectable("configs_dir", configs_dir)

    config.override_setting(
        "USE_CVXPY", use_cvpxy  # use ortools integerizer instead of cvxpy
    )
    integer_weights_df = do_simul_integerizing(
        trace_label="label",
        incidence_df=incidence_df,
        sub_weights=sub_zone_weights,
        sub_controls_df=sub_controls_df,
        control_spec=control_spec,
        total_hh_control_col="num_hh",
        sub_geography="TRACT",
        sub_control_zones=sub_control_zones,
    )

    assert (
        integer_weights_df.integer_weight.values
        == [0, 14, 10, 49, 1, 1, 0, 0, 0, 0, 46, 29]
    ).all()

    print("\ntest_simul_integerizer integer_weights_df\n", integer_weights_df)


def test_cap_household_weights_preserves_zone_totals():
    weights = pd.DataFrame(
        {1: [0.6, 0.4], 2: [0.6, 0.4]},
        index=pd.Index([1, 2], name="hh_id"),
    )
    integerized_weights = pd.DataFrame(
        {
            "hh_id": [1, 2, 1, 2],
            "TAZ": [1, 1, 2, 2],
            "balanced_weight": [0.6, 0.4, 0.6, 0.4],
            "integer_weight": [1, 0, 1, 0],
        },
    )
    capped_weights = cap_household_weights(
        integerized_weights,
        weights,
        "TAZ",
        max_household_weight=1,
    )

    assert capped_weights.groupby("hh_id")["integer_weight"].sum().max() == 1
    assert capped_weights.groupby("TAZ")["integer_weight"].sum().tolist() == [1, 1]


def test_cap_household_weights_uses_target_zone_household_totals():
    weights = pd.DataFrame(
        {"TAZ_1": [1.6, 1.4]},
        index=pd.Index([1, 2], name="hh_id"),
    )
    integerized_weights = pd.DataFrame(
        {
            "hh_id": [1, 2],
            "TAZ": ["TAZ_1", "TAZ_1"],
            "balanced_weight": [1.6, 1.4],
            "integer_weight": [2, 1],
        },
    )

    capped_weights = cap_household_weights(
        integerized_weights,
        weights,
        "TAZ",
        max_household_weight=1,
        zone_household_totals=pd.Series({"TAZ_1": 1}),
    )

    assert capped_weights["integer_weight"].sum() == 1


def test_cap_household_weights_accepts_coalesced_rounding_differences():
    weights = pd.DataFrame(
        {"TAZ_1": [1.6, 0.4]},
        index=pd.Index([1, 2], name="hh_id"),
    )
    integerized_weights = pd.DataFrame(
        {
            "hh_id": [1, 2],
            "TAZ": ["TAZ_1", "TAZ_1"],
            "balanced_weight": [1.6, 0.4],
            "integer_weight": [0, 5],
        },
    )

    capped_weights = cap_household_weights(
        integerized_weights,
        weights,
        "TAZ",
        max_household_weight=1,
        zone_household_totals=pd.Series({"TAZ_1": 2}),
    )

    assert capped_weights.set_index("hh_id")["integer_weight"].to_dict() == {
        1: 1,
        2: 1,
    }


def test_cap_household_weights_reallocates_group_roundups_by_size():
    weights = pd.DataFrame(
        {"TAZ_1": [1.4, 0.4]},
        index=pd.Index([5, 6], name="group_id"),
    )
    integerized_weights = pd.DataFrame(
        {
            "group_id": [5, 6],
            "TAZ": ["TAZ_1", "TAZ_1"],
            "balanced_weight": [1.4, 0.4],
            "integer_weight": [2, 1],
        },
    )

    capped_weights = cap_household_weights(
        integerized_weights,
        weights,
        "TAZ",
        max_household_weight=1,
        group_sizes=pd.Series([1, 3], index=pd.Index([5, 6], name="group_id")),
    )

    assert capped_weights["integer_weight"].sum() == 3
    assert capped_weights.set_index("group_id")["integer_weight"].to_dict() == {
        5: 1,
        6: 2,
    }


def test_cap_coalesced_household_weights_reconciles_worker_roundups():
    coalesced_weights = pd.DataFrame(
        {
            "hh_id": [1, 2, 1, 2],
            "PUMA": [10, 10, 10, 10],
            "TAZ": [1, 1, 2, 2],
            "balanced_weight": [0.6, 0.4, 0.6, 0.4],
            "integer_weight": [1, 0, 1, 0],
        },
    )

    capped_weights = cap_coalesced_household_weights(
        coalesced_weights,
        household_id_col="hh_id",
        seed_geography="PUMA",
        sub_geography="TAZ",
        max_household_weight=1,
    )

    assert capped_weights.groupby("hh_id")["integer_weight"].sum().max() == 1
    assert capped_weights.groupby("TAZ")["integer_weight"].sum().tolist() == [1, 1]


def test_cap_coalesced_household_weights_reconciles_across_slices():
    coalesced_weights = pd.DataFrame(
        {
            "hh_id": [1, 2, 1, 2],
            "RING": [3, 3, 3, 3],
            "SA3": [10, 10, 20, 20],
            "TZ": [101, 101, 201, 201],
            "balanced_weight": [1.6, 0.4, 1.6, 0.4],
            "integer_weight": [2, 0, 2, 0],
        },
    )

    before = coalesced_weights.pivot(
        index="hh_id", columns="SA3", values="integer_weight"
    )
    assert before.loc[1].max() == 2
    assert before.loc[1].sum() > 2

    capped_weights = cap_coalesced_household_weights(
        coalesced_weights,
        household_id_col="hh_id",
        seed_geography="RING",
        sub_geography="TZ",
        max_household_weight=2,
        zone_household_totals=pd.Series({101: 2, 201: 2}),
    )

    assert capped_weights.groupby("hh_id")["integer_weight"].sum().max() == 2
    assert capped_weights.groupby("TZ")["integer_weight"].sum().to_dict() == {
        101: 2,
        201: 2,
    }


def test_cap_coalesced_household_weights_raises_when_cap_is_infeasible():
    coalesced_weights = pd.DataFrame(
        {
            "hh_id": [1, 2, 1, 2],
            "RING": [3, 3, 3, 3],
            "SA3": [10, 10, 20, 20],
            "TZ": [101, 101, 201, 201],
            "balanced_weight": [0.5, 0.5, 0.5, 0.5],
            "integer_weight": [1, 1, 1, 1],
        },
    )

    with pytest.raises(RuntimeError, match="could not enforce the hard household"):
        cap_coalesced_household_weights(
            coalesced_weights,
            household_id_col="hh_id",
            seed_geography="RING",
            sub_geography="TZ",
            max_household_weight=1,
            zone_household_totals=pd.Series({101: 2, 201: 2}),
        )


@pytest.mark.parametrize(
    "use_cvpxy",
    [True, False],
    ids=["use_cvpxy", "use_ortools"],
)
def test_sequential_integerizer(use_cvpxy):
    inject.add_injectable("configs_dir", configs_dir)

    config.override_setting(
        "USE_CVXPY", use_cvpxy  # use ortools integerizer instead of cvxpy
    )
    integer_weights_df = do_sequential_integerizing(
        trace_label="label",
        incidence_df=incidence_df,
        sub_weights=sub_zone_weights,
        sub_controls_df=sub_controls_df,
        control_spec=control_spec,
        total_hh_control_col="num_hh",
        sub_geography="TRACT",
        sub_control_zones=sub_control_zones,
    )

    print("\ntest_sequential_integerizer integer_weights_df\n", integer_weights_df)

    assert (
        integer_weights_df.integer_weight.values
        == [0, 14, 10, 49, 1, 1, 0, 0, 0, 0, 46, 29]
    ).all()
