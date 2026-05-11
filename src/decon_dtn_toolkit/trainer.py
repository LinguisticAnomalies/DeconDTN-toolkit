import collections
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.version
import wandb
from torch.utils.data import DataLoader

from decon_dtn_toolkit import algorithms, hparams_registry
from decon_dtn_toolkit.datasets import ProvenanceShiftDataset
from decon_dtn_toolkit.utils import misc, train_utils


class TrainConfig(dict):
    """Configuration container for training domain generalization algorithms.

    Args:
        algorithm (Optional[str]): Algorithm name to train.
        model_id (Optional[str]): HuggingFace model ID.
        hparams (Optional[str]): JSON-serialized hyperparameter dict.
        dataset (Optional[str]): Dataset name.
        root (Optional[str]): Path to dataset files.
        steps (Optional[int]): Number of training steps.
        output_dir (Optional[str]): Output directory path.
        checkpoint_freq (Optional[int]): Checkpoint and evaluate every N steps.
        save_model_every_checkpoint (Optional[bool]): Save model weights at every checkpoint.
        skip_model_save (Optional[bool]): Skip saving model weights entirely.
        hparams_seed (Optional[int]): Seed for random hparams, 0 = use defaults.
        trial_seed (Optional[int]): Trial number, seeds data split and random hparams.
        seed (Optional[int]): Meta seed for everything else.
        es_criteria (Optional[str]): Early stopping criteria.
        es_patience (Optional[int]): Early stopping patience.
        algorithm_dict (Optional[str]): Path to a pre-trained algorithm checkpoint.
        batch_size (Optional[int]): Batch size per domain.
        num_workers (Optional[int]): Number of dataset worker processes.
        wandb (Optional[bool]): Enable W&B logging.
        train_size (Optional[float]): Size of training set as proportion or absolute number.
        validation_size (Optional[float]): Size of validation set.
        test_size (Optional[float]): Size of test set.
        n_test_env (Optional[int]): Number of test distributions under provenance shift.
        alpha_train (Optional[float]): Confounding strength for training set alpha_tr.
        alpha_test (Optional[float]): Confounding strength for test set alpha_te.
        pz (Optional[float]): Marginal probability P(Z) for sampling.
        py (Optional[float]): Marginal probability P(Y) for sampling.
    """

    def __init__(
        self,
        root="",
        dataset="SHAC",
        algorithm="ERM",
        model_id="google-bert/bert-base-uncased",
        seed=0,
        trial_seed=0,
        hparams_seed=0,
        steps=500,
        checkpoint_freq=50,
        output_dir="train_output",
        skip_model_save=False,
        save_model_every_checkpoint=False,
        es_criteria="IIDWorstAccuracy",
        es_patience=2,
        algorithm_dict=None,
        batch_size=64,
        hparams="{}",
        num_workers=8,
        wandb=False,
        # Dataset Config
        train_size=0.6,
        validation_size=0.2,
        test_size=0.2,
        n_test_env=10,
        alpha_train=0.25,
        alpha_test=None,
        pz=0.5,
        py=0.5,
        **kwargs,
    ):
        params = {k: v for k, v in locals().items() if k not in ("self", "kwargs", "__class__")}
        params.update(kwargs)
        super().__init__(params)

    @property
    def input_shape(self):
        # no. input sentences
        if isinstance(self.text_col, str):
            input_shape = 1
        elif isinstance(self.text_col, list):
            input_shape = len(self.text_col)
        else:
            raise NotImplementedError
        return input_shape

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            print(f"'TrainConfig' object has no attribute '{key}'")

    def __setattr__(self, key, value):
        # Check if the key is already a property or a real class attribute
        if key in self.__class__.__dict__ or key in self.__dict__:
            super().__setattr__(key, value)
        else:
            self[key] = value

    def __repr__(self):
        return f"TrainConfig({super().__repr__()})"


class Trainer:
    """Orchestrates training and evaluation of domain generalization algorithms.

    The Trainer handles the full training pipeline: data splitting, algorithm
    initialization, the training loop with checkpointing, evaluation on multiple
    environments, early stopping, and model serialization.

    Two-stage algorithms (JTT, DFR, DualFilter, TAPER, DAPPER) are supported
    via the `first_stage_step_frac` hyperparameter, which controls when the
    trainer switches from the first training stage to the second.

    Args:
        dataset: A ProvenanceShiftDataset instance providing text_col, label_col,
            attribute_col, and data splitting via alpha_split().
        config: TrainConfig dict-like object. Supports attributes via dot notation
            (e.g., config.algorithm). Handles dataset-specific parameters like
            alpha_train, alpha_test, pz, py for confounding control, and es_criteria
            (IIDMicroAccuracy or IIDWorstAccuracy) for early stopping.

    Attributes:
        args: The merged configuration arguments.
        hparams: Hyperparameters for the algorithm (loaded from registry, possibly
            randomized, and updated with any user-provided overrides).
        dataset: The input dataset.
        algorithm: The trained algorithm model (set after train() completes).

    Examples:
        >>> from decon_dtn_toolkit import datasets
        >>> from decon_dtn_toolkit.trainer import TrainConfig, Trainer
        >>> dataset = vars(datasets)["Amazon_Reviews_2018"](root="/path/to/data")
        >>> config = TrainConfig(algorithm="DANN", steps=500, batch_size=64)
        >>> model = Trainer(dataset=dataset, config=config)
        >>> model.train()
        >>> model.predict()

    Outputs:
        The training results of each checkpoint will be stored in a `result.jsonl` in `output_path`.
        Each line in `result.jsonl` represents evaluation results of one checkpoint. Keys in each line include
        - `args`: the dictionary Trainer config
        - `epoch`: epoch at checkpointing
        - `step`: step at checkpointing
        - `loss`: averaged train loss between checkpoints
        - `mem_gb`: peak GPU usage between checkpoints
        - `step_time`: averaged time for each update step
        - `{subset}_{metric}_{average method}`: metric of a subset using an averaged method
        (macro, micro, and worst) over provenances. For example, `train_f1_micro` represents the
        micro-averaged f1 score in the train set.
        - `{subset}_{provenance}_{metric}`: metric of a specific provenance. For example,
        `train_1_acc` represents the accuracy score in provenance `1` in the train set, and
        `test_3_0_f1` represents the f1 score in provenance `0` in the third shifted test set.
        Along with the result JSON, `Trainer` supplies files including `out.txt` recording logs,
        `err.txt` recording error logs, and `done` indicating the training has successfully completed.
    """

    def __init__(self, dataset: ProvenanceShiftDataset, config: TrainConfig):
        args = config
        hparams = json.loads(args.hparams)
        args["hparams"] = hparams

        # Pass dataset info
        args.update(
            {
                "text_col": dataset.text_col,
                "label_col": dataset.label_col,
                "domain_col": dataset.attribute_col,
                "num_classes": dataset.n_label,
                "num_domain": dataset.n_label,
            }
        )
        args["hparams"]["model_id"] = args.model_id

        self.args = args
        self.hparams = args["hparams"]
        self.dataset = dataset
        self.algorithm = None

    def train(self):
        args = self.args
        hparams = self.hparams

        if args.wandb:
            run = wandb.init(name=args.algorithm + "_" + args.dataset + "_" + args.hparams_seed, config=args)

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        if any([args.n_test_env, args.alpha_train, args.alpha_test, args.pz, args.py]):
            train_df, val_df, test_df, test_ids = self.dataset.alpha_split(
                train_size=args.train_size,
                validation_size=args.validation_size,
                test_size=args.test_size,
                n_test_env=args.n_test_env,
                alpha_train=args.alpha_train,
                alpha_test=args.alpha_test,
                pz=args.pz,
                py=args.py,
                random_state=args.trial_seed,
            )
        else:
            train_df, val_df, test_df = self.dataset.alpha_split(
                train_size=args.train_size, validation_size=args.validation_size, test_size=args.test_size
            )
            test_ids = None

        os.makedirs(args.output_dir, exist_ok=True)
        sys.stdout = misc.Tee(os.path.join(args.output_dir, "out.txt"))
        sys.stderr = misc.Tee(os.path.join(args.output_dir, "err.txt"))

        print("Environment:")
        print("\tPython: {}".format(sys.version.split(" ")[0]))
        print(f"\tPyTorch: {torch.__version__}")
        print(f"\tCUDA: {torch.version.cuda}")
        print(f"\tCUDNN: {torch.backends.cudnn.version()}")
        print(f"\tNumPy: {np.__version__}")

        if args.hparams_seed == 0:
            hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
        else:
            hparams = hparams_registry.random_hparams(
                args.algorithm, args.dataset, misc.seed_hash(args.hparams_seed, args.trial_seed)
            )
        if args.hparams:
            hparams.update(args.hparams)
        args.hparams = hparams

        print("Args:")
        for k, v in sorted(args.items()):
            print(f"\t{k}: {v}")

        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        in_splits = []
        out_splits = []

        # alg-specific hparams passing
        if args.algorithm in ["Backdoor"]:
            hparams["pz"] = args.pz

        if args.algorithm in ["DAPPER"]:
            hparams["alpha_train"] = args.alpha_train

        if args.algorithm in ["JTT", "DFR", "DualFilter", "TAPER", "DAPPER"]:
            args.steps *= 2
            hparams["steps"] = args.steps

        # alg-specific data processing
        if args.algorithm in ["UpSampling", "DownSampling"]:
            if args.algorithm == "UpSampling":
                train_df = train_utils.rebalance_attribute_label_distribution(
                    train_df, args.domain_col, args.label_col, "up_sampling"
                )
            else:
                train_df = train_utils.rebalance_attribute_label_distribution(
                    train_df, args.domain_col, args.label_col, "down_sampling"
                )

        if args.algorithm in ["DFR"]:
            # Concat balaced subsets to the df as envs in the 2nd stage
            train_df = train_utils.concat_balanced_subset(train_df, args.domain_col, args.label_col)
            val_df = train_utils.concat_balanced_subset(val_df, args.domain_col, args.label_col)

        if args.algorithm == "ERM_Single_Batch":
            train_df[args.domain_col] = 0

        if args.algorithm == "DAPPER" and args.alpha_train < 1:
            train_df[args.domain_col] = 1 - train_df[args.domain_col]
            val_df[args.domain_col] = 1 - val_df[args.domain_col]
            test_df[args.domain_col] = 1 - test_df[args.domain_col]

        train_domain_names = sorted(train_df[args.domain_col].unique(), key=train_utils.sort_key)
        val_domain_names = sorted(val_df[args.domain_col].unique(), key=train_utils.sort_key)

        for domain in train_domain_names:
            train_df_domain = train_df[train_df[args.domain_col] == domain]
            dataset_in = train_utils.TextDataset(
                train_df_domain[args.text_col], train_df_domain[args.label_col], args.model_id
            )
            in_splits.append(dataset_in)

        for domain in val_domain_names:
            val_df_domain = val_df[val_df[args.domain_col] == domain]
            dataset_in = train_utils.TextDataset(
                val_df_domain[args.text_col], val_df_domain[args.label_col], args.model_id
            )
            out_splits.append(dataset_in)

        train_loaders = [
            train_utils.InfiniteDataLoader(
                dataset=env, weights=None, batch_size=args["batch_size"], num_workers=args.num_workers
            )
            for i, env in enumerate(in_splits)
        ]

        eval_loaders_train = [
            train_utils.FastDataLoader(dataset=env, batch_size=args["batch_size"], num_workers=args.num_workers)
            for env in in_splits
        ]

        eval_loaders_val = [
            train_utils.FastDataLoader(dataset=env, batch_size=args["batch_size"], num_workers=args.num_workers)
            for env in out_splits
        ]

        train_loader_names = ["train_" + str(name) for name in train_domain_names]
        val_loader_names = ["val_" + str(name) for name in val_domain_names]
        test_loader_names = [[f"test_{i}_{j}" for j in range(args.num_domain)] for i in range(args.n_test_env)]

        if test_df is not None:
            attribute_test = np.array(test_df[args.domain_col], dtype=int)
            if args.algorithm in ["DualFilter", "TAPER", "DAPPER"]:
                test_dataset = train_utils.TextDataset(test_df[args.text_col], test_df[args.domain_col], args.model_id)
            else:
                test_dataset = train_utils.TextDataset(test_df[args.text_col], test_df[args.label_col], args.model_id)
            # A dataloader without shuffle
            test_loader = DataLoader(
                dataset=test_dataset, batch_size=hparams["batch_size"], num_workers=args.num_workers, shuffle=False
            )
        else:
            test_loader = None

        algorithm_class = algorithms.get_algorithm_class(args.algorithm)
        algorithm = algorithm_class(args.input_shape, args.num_classes, args.num_domain, hparams)

        if args.algorithm_dict is not None:
            algorithm.load_state_dict(torch.load(args.algorithm_dict))

        algorithm.to(device)

        train_minibatches_iterator = zip(*train_loaders, strict=False)
        checkpoint_vals = collections.defaultdict(lambda: [])

        # steps_per_epoch = min([len(env)/hparams['batch_size'] for env,_ in in_splits])
        steps_per_epoch = max([len(env) / args["batch_size"] for env in in_splits])

        n_steps = args.steps
        checkpoint_freq = args.checkpoint_freq

        def save_checkpoint(filename):
            if args.skip_model_save:
                return
            save_dict = {
                "args": vars(args),
                "model_num_classes": args.num_classes,
                "model_num_domains": args.num_domain,
                "model_dict": algorithm.state_dict(),
            }
            torch.save(save_dict, os.path.join(args.output_dir, filename))

        start_step = 0
        last_results_keys = None
        val_metrics_optimal = -1
        es_cnt = 0
        step_optimal = -1
        first_stage_step_frac = hparams.get("first_stage_step_frac", 0)
        transition_step = int(first_stage_step_frac * n_steps)
        attribute_prediction = args.algorithm in ["DualFilter", "TAPER", "DAPPER"]

        step = start_step
        while step < n_steps:
            # reinitialize es for 2-stage algs
            if step == transition_step:
                val_metrics_optimal = -1
                es_cnt = 0
                step_optimal = -1
                if args.algorithm in ["DualFilter", "TAPER", "DAPPER"]:
                    test_dataset = train_utils.TextDataset(
                        test_df[args.text_col], test_df[args.label_col], args.model_id
                    )
                    test_loader = DataLoader(
                        dataset=test_dataset,
                        batch_size=hparams["batch_size"],
                        num_workers=args.num_workers,
                        shuffle=False,
                    )
                    attribute_prediction = False

            step_start_time = time.time()
            minibatches_device = [(x.to(device), y.to(device)) for x, y in next(train_minibatches_iterator)]

            step_vals = algorithm.update(minibatches_device)
            checkpoint_vals["step_time"].append(time.time() - step_start_time)

            for key, val in step_vals.items():
                checkpoint_vals[key].append(val)

            if (step % checkpoint_freq == 0) or (step == n_steps - 1):
                results = {
                    "step": step,
                    "epoch": step / steps_per_epoch,
                }

                for key, val in checkpoint_vals.items():
                    results[key] = np.mean(val)

                train_results = train_utils.evaluate(
                    algorithm=algorithm,
                    loaders=eval_loaders_train,
                    num_classes=args.num_classes,
                    device=device,
                    attribute_prediction=attribute_prediction,
                    subset_name="train",
                    loader_names=train_loader_names,
                )
                val_results = train_utils.evaluate(
                    algorithm=algorithm,
                    loaders=eval_loaders_val,
                    num_classes=args.num_classes,
                    device=device,
                    attribute_prediction=attribute_prediction,
                    subset_name="val",
                    loader_names=val_loader_names,
                )
                results.update(train_results)
                results.update(val_results)

                results["mem_gb"] = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0 * 1024.0)

                results_keys = sorted(results.keys(), key=train_utils.sort_key)
                results_keys = [x for x in results_keys if ("train" not in x and "val" not in x) or x.endswith("acc")]
                if results_keys != last_results_keys:
                    train_utils.print_row(results_keys, colwidth=12)
                    last_results_keys = results_keys
                train_utils.print_row([results[key] for key in results_keys], colwidth=12)

                results.update({"args": args})

                if test_loader:
                    test_results = train_utils.evaluate(
                        algorithm=algorithm,
                        loaders=test_loader,
                        num_classes=args.num_classes,
                        device=device,
                        subset_name="test",
                        loader_names=test_loader_names,
                        attribute_prediction=attribute_prediction,
                        attributes=attribute_test,
                        sample_ids=test_ids,
                    )
                    results.update(test_results)

                if args.wandb:
                    wandb_results = results
                    wandb_results.pop("args")
                    wandb_results.pop("hparams")
                    run.log(results, step=step)

                # Model Selection
                # Exclude metrics of balanced subse. Use native training set.
                # In domain validation micro-average accuracy
                if args.es_criteria == "IIDMicroAccuracy":
                    pattern = re.compile(r"^(?!.*_b_).*_acc$")
                    val_metrics = np.mean([v for k, v in val_results.items() if pattern.match(k)])
                # In domain validation worst accuracy
                elif args.es_criteria == "IIDWorstAccuracy":
                    pattern = re.compile(r"^(?!.*_b_).*_acc$")
                    val_metrics = np.min([v for k, v in val_results.items() if pattern.match(k)])
                else:
                    raise NotImplementedError
                if val_metrics_optimal < val_metrics:
                    val_metrics_optimal = val_metrics
                    step_optimal = step
                else:
                    es_cnt += 1

                if es_cnt > args.es_patience:
                    # es for JTT & DFR 1st stage
                    if args.algorithm in ["JTT", "DFR", "DualFilter", "TAPER", "DAPPER"] and step < transition_step:
                        # skip to the end of the 1st stage
                        step = transition_step - 1
                        algorithm.step = transition_step
                        print("Earyly Stopping 1st Stage Training. Criteria: " + args.es_criteria)
                    else:
                        print("Earyly Stopping. Criteria: " + args.es_criteria)
                        break

                epochs_path = os.path.join(args.output_dir, "results.jsonl")
                with open(epochs_path, "a") as f:
                    f.write(json.dumps(results, sort_keys=True) + "\n")

                start_step = step + 1
                checkpoint_vals = collections.defaultdict(lambda: [])
            step += 1

        save_checkpoint(args.algorithm + ".pkl")
        print("Optimal Step: " + str(step_optimal))
        self.algorithm = algorithm

        with open(os.path.join(args.output_dir, "done"), "w") as f:
            f.write("done")

    def predict(self, test_df):
        args = self.args
        hparams = self.hparams

        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        if not self.algorithm:
            algorithm_class = algorithms.get_algorithm_class(args.algorithm)
            algorithm = algorithm_class(args.input_shape, args.num_classes, args.num_domain, hparams)
            model_dict = torch.load(os.path.join(args.output_dir, args.algorithm + ".pkl"))
            state_dict = {}
            for k, v in model_dict["model_dict"].items():
                if args.algorithm == "GroupDRO" and k == "q":
                    continue
                elif args.algorithm == "Fish" and not k.startswith("network.net"):
                    continue
                elif k.startswith(args.algorithm + "."):
                    new_k = k[len(args.algorithm + 1) :]  # remove the prefix
                else:
                    new_k = k
                state_dict[new_k] = v
            algorithm.load_state_dict(state_dict)
        else:
            algorithm = self.algorithm
        algorithm.to(device)

        dataset_test = train_utils.TextDataset(test_df[args.text_col], test_df[args.label_col], args.model_id)

        test_loader = DataLoader(
            dataset=dataset_test, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False
        )

        all_logits = []
        all_labels = []
        algorithm.eval()
        with torch.no_grad():
            for x, label in test_loader:
                x = x.to(device)
                p = algorithm.predict(x)
                all_logits.append(p)
                all_labels.append(label)
        all_logits = torch.cat(all_logits, dim=0)[:, 1].cpu().numpy()
        all_probs = 1 / (1 + np.exp(-all_logits))
        all_labels = torch.cat(all_labels, dim=0).cpu().numpy().ravel()
        return all_probs
