from pathlib import Path
import pandas as pd

from populationsim.core import tracing, inject, pipeline, mp_tasks

TAZ_COUNT = 36
TAZ_100_HH_COUNT = 33
TAZ_100_HH_REPOP_COUNT = 26


def setup_function(func):
    example_dir = Path(__file__).parent.parent / "examples"
    example_configs_dir = example_dir / "example_test" / "configs"
    configs_dir = Path(__file__).parent / "configs"
    mp_configs_dir = example_dir / "example_test" / "configs_mp"
    output_dir = Path(__file__).parent / "output"
    data_dir = example_dir / "example_test" / "data"

    inject.add_injectable(
        "configs_dir", [mp_configs_dir, configs_dir, example_configs_dir]
    )
    inject.add_injectable("output_dir", output_dir)
    inject.add_injectable("data_dir", data_dir)

    tracing.config_logger()

    tracing.delete_output_files("csv")
    tracing.delete_output_files("txt")
    tracing.delete_output_files("yaml")


def regress():

    expanded_household_ids = pipeline.get_table("expanded_household_ids")
    assert isinstance(expanded_household_ids, pd.DataFrame)
    taz_hh_counts = expanded_household_ids.groupby("TAZ").size()
    assert len(taz_hh_counts) == TAZ_COUNT
    assert taz_hh_counts.loc[100] == TAZ_100_HH_COUNT

    # output_tables action: skip
    output_dir = Path(__file__).parent / "output"

    assert not (output_dir / "households.csv").exists()
    assert (output_dir / "summary_DISTRICT_1.csv").exists()

    expected_hh_ids = pd.read_parquet(
        Path(__file__).parent / "expected" / "expanded_mp.parquet"
    )

    # Compare the two dataframes
    assert expanded_household_ids.equals(expected_hh_ids)


def teardown_function(func):
    inject.clear_cache()
    inject.reinject_decorated_tables()


def test_mp_run():

    # Debugging ----------------------
    run_list = mp_tasks.get_run_list()
    mp_tasks.print_run_list(run_list)
    # --------------------------------

    # do this after config.handle_standard_args, as command line args
    # may override injectables
    injectables = ["data_dir", "configs_dir", "output_dir"]
    injectables = {k: inject.get_injectable(k) for k in injectables}

    mp_tasks.run_multiprocess(injectables)

    pipeline.open_pipeline("_")
    regress()
    pipeline.close_pipeline()


def test_mp_coalesce_caps_households_across_slices(monkeypatch, tmp_path):
    from populationsim import balancing

    worker_weights = [
        pd.DataFrame(
            {
                "hh_id": [1, 2],
                "RING": [3, 3],
                "SA3": [10, 10],
                "TZ": [101, 101],
                "balanced_weight": [0.6, 0.4],
                "integer_weight": [1, 0],
            }
        ),
        pd.DataFrame(
            {
                "hh_id": [1, 2],
                "RING": [3, 3],
                "SA3": [20, 20],
                "TZ": [201, 201],
                "balanced_weight": [0.6, 0.4],
                "integer_weight": [1, 0],
            }
        ),
    ]
    process_names = ["mp_sub_balancing_0", "mp_sub_balancing_1"]
    hdf_key = "/TZ_weights/checkpoint"
    for process_name, weights in zip(process_names, worker_weights, strict=True):
        with pd.HDFStore(tmp_path / f"{process_name}.h5", mode="w") as store:
            store[hdf_key] = weights

    tables = {
        "RING_controls": pd.DataFrame({"num_hh": [2]}, index=[3]),
        "TZ_controls": pd.DataFrame({"num_hh": [1, 1]}, index=[101, 201]),
        "incidence_table": pd.DataFrame(index=[1, 2]),
    }

    monkeypatch.setattr(
        mp_tasks.inject,
        "get_injectable",
        lambda name: "pipeline.h5" if name == "pipeline_file_name" else None,
    )
    monkeypatch.setattr(
        mp_tasks.config,
        "build_output_file_path",
        lambda file_name, use_prefix: tmp_path / f"{use_prefix}.h5",
    )
    monkeypatch.setattr(
        mp_tasks,
        "pipeline_table_keys",
        lambda store: ("checkpoint", {"TZ_weights": hdf_key}),
    )
    monkeypatch.setattr(
        mp_tasks,
        "build_slice_rules",
        lambda slice_info, pipeline_tables: {"TZ_weights": {"slice_by": None}},
    )
    monkeypatch.setattr(balancing, "get_max_household_weight", lambda *args: 1)
    settings = {
        "USE_HARD_CONSTRAINTS": True,
        "NO_INTEGERIZATION_EVER": False,
        "seed_geography": "RING",
        "total_hh_control": "num_hh",
        "household_id_col": "hh_id",
        "max_expansion_factor": 1,
    }
    monkeypatch.setattr(
        mp_tasks.config,
        "setting",
        lambda name, default=None: settings.get(name, default),
    )
    monkeypatch.setattr(mp_tasks.pipeline, "open_pipeline", lambda checkpoint: None)
    monkeypatch.setattr(
        mp_tasks.pipeline, "get_table", lambda table_name: tables[table_name]
    )
    monkeypatch.setattr(
        mp_tasks.pipeline,
        "replace_table",
        lambda table_name, table: tables.__setitem__(table_name, table),
    )
    monkeypatch.setattr(mp_tasks.pipeline, "add_checkpoint", lambda checkpoint: None)
    monkeypatch.setattr(mp_tasks.pipeline, "close_pipeline", lambda: None)
    monkeypatch.setattr(mp_tasks, "debug", lambda message: None)
    monkeypatch.setattr(mp_tasks, "info", lambda message: None)
    monkeypatch.setattr(mp_tasks, "warning", lambda message: None)

    mp_tasks.coalesce_pipelines(
        process_names,
        {"coalesce": ["TZ_weights"]},
    )

    capped_weights = tables["TZ_weights"]
    assert capped_weights.groupby("hh_id")["integer_weight"].sum().max() == 1
    assert capped_weights.groupby("TZ")["integer_weight"].sum().to_dict() == {
        101: 1,
        201: 1,
    }
