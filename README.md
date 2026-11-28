# pm25-ncr (preliminary skeleton)

    pip install -e .
    python examples/make_dummy_stations.py                  # DUMMY ground data, remove once DENR-EMB arrives
    python -m src.core.runner -c configs/exp01.yaml
    python -m src.core.runner -c configs/exp02_noaod_ridge.yaml
    python examples/compare_runs.py runs exp01 exp02_noaod_ridge

Switch `backend: synthetic` -> `gee` (and set `gee.project`) in the config for real predictors.
Rerun one stage: `--only train evaluate`. Ignore the extract cache: `--force`.

Add a source/model: one new file in src/sources or src/models + one config entry. See src/models/ridge.py.
