# Computational cost (Table I of the paper)

`model_costs.csv` is measured by `experiments/cost_benchmark/benchmark_costs.py` on the first Test A fold (2,472 training
and 618 test jobs) with the saved settings of that fold; `model_costs.json` records the environment. Training time includes
calibration and excludes tuning. Prediction time excludes feature extraction. Timings depend on the hardware.

`results/experiment_1/cost_of_methods.csv` is an earlier measurement with different definitions. The paper does not use it.

    python experiments/cost_benchmark/benchmark_costs.py --repo . --features results/experiment_1/restricted/features_W10_min30.csv.gz --output results/cost_benchmark/model_costs.csv
