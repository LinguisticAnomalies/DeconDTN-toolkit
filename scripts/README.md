## Scripts
### train.py
Args in `train.py` are aligned with `Train_Config` ([[docs]](../docs/trainer)). For example, to train an ERM model on the MultiNLI dataset
```bash
.venv/bin/python3 scripts/train.py --algorithm ERM --dataset MultiNLI --root ''
```

### sweep.py
The `sweep.py` script is designed to run hyperparameter sweeps for training models using various datasets and algorithms. It supports launching jobs in different environments (local, dummy, multi-GPU) and can handle multiple datasets and algorithms simultaneously. The script creates a new output directory for each unique combination of arguments and all jobs are launched with a seed based on dataset, algorithm, hparams_seed, and trial_seed.

Basic command structure:
```bash
.venv/bin/python3 scripts/sweep.py <command> --command_launcher <launcher_type> [Sweep_Config] [Train_Config]
```

#### Commands
- `launch`: Launch all jobs in the sweep
- `delete_incomplete`: Delete incomplete jobs (those that were interrupted)

#### Launcher Types
The `--command_launcher` argument specifies how jobs are executed:
1. `local`: Run commands serially on the local machine. Only runs jobs that haven't been started would be launch.
2. `dummy`: Print commands without executing them (useful for testing)
3. `multi_gpu`: Launch commands using all available GPUs in parallel


#### Sweep Configuration
- `--command`: Choose between 'launch' and 'delete_incomplete'
- `--command_launcher`: Type of launcher to use (local, dummy, multi_gpu)
- `--n_trials`: Number of trials to run per random seed (default: 3)
- `--n_hparams_from`: Starting index for hyperparameter seeds (default: 0)
- `--n_hparams`: Number of hyperparameter seeds to test (default: 20)
- `--skip_confirmation`: Skip confirmation prompts
- `--datasets`: List of datasets to use (default: all datasets)
- `--roots`: List of root directories for datasets (required)
- `--algorithms`: List of algorithms to use (default: all algorithms)
- `--optimal_hparam_dir`: Path to JSON file with optimal hyperparameters

if a JSON file with optimal hyperparameters is provided using `--optimal_hparam_dir`, these hyperparams will overwrite the random hyperparameters. It's useful when the optimal hyperparams are identified.

#### Train Configuration
Train args in `sweep.py` are aligned with `train.py` and `Train_Config` ([[docs]](../docs/trainer)). To be noted that they will be applied

#### Examples
To launch a sweep with multiple datasets and algorithms, ue `--datasets`, `--algorithms`, and `--roots` with space-separated values to specify multiple datasets and algorithms. The script will run all combinations of the specified datasets and algorithms. For example:
```bash
python scripts/sweep.py launch --command_launcher local --output_dir ./sweep_results --roots /path/to/MultiNLI /path/to/SHAC --datasets MultiNLI SHAC --algorithms ERM IRM --n_trials 2 --n_hparams 5
```

Use dummy launcher for testing:
```bash
python scripts/sweep.py launch --command_launcher dummy --output_dir ./sweep_results --roots /path/to/MultiNLI --datasets MultiNLI --algorithms ERM --n_trials 1 --n_hparams 3
```

Delete incomplete jobs:
```bash
python scripts/sweep.py delete_incomplete --command_launcher local --output_dir ./sweep_results --roots ./path/to/SHAC --datasets MultiNLI --algorithms ERM
```

### list_top_hparams.py
The `list_top_hparams.py` script identifies the best hyperparameters from training runs. It generates:
1. `optimal_hparams.json` - A JSON file mapping datasets and algorithms to their optimal hyperparameters
2. LaTeX tables showing the optimal hyperparameters for each algorithm and dataset combination

#### Usage
```bash
python scripts/list_top_hparams.py --output_dir <path_to_training_results> [optional arguments]
```
- `--output_dir`: Directory containing training results (default: "train_output")
- `--depth`: How many layers to descend when searching for results (default: 2)
- `--criteria`: Evaluation criteria to select optimal hyperparameters (default: "val_acc_worst")
- `--rows_per_table`: Number of rows per LaTeX table (default: 55)

#### Using Generated JSON with sweep.py
The generated `optimal_hparams.json` file can be used with `sweep.py` by specifying it with the `--optimal_hparam_dir` argument:

```bash
python scripts/sweep.py launch --command_launcher local --output_dir ./sweep_results --roots /path/to/MultiNLI /path/to/SHAC --datasets MultiNLI SHAC --algorithms ERM IRM --n_trials 2 --n_hparams 5 --optimal_hparam_dir ./train_output/optimal_hparams.json
```

