import os
import json
import torch
from torch.utils.data import DataLoader
import time
import collections
from dataclasses import dataclass, field
import pandas as pd
from typing import List, Optional
import random
import numpy as np
import sys
import re
from DeconT.models import algorithms
from DeconT.models import misc, hparams_registry, dataset
from DeconT.data.datasets import ProvenanceShiftDataset
import wandb


class TrainConfig(dict):
    def __init__(self, **kwargs):
        defaults = {
            "dataset": "SHAC",
            "algorithm": "ERM",
            "model_id": "google-bert/bert-base-uncased",
            "seed": 0,
            "trial_seed": 0,
            "hparams_seed": 0,
            "steps": 500,
            "checkpoint_freq": 50,
            "output_dir": "train_output",
            "skip_model_save": False,
            "save_model_every_checkpoint": False,
            "model_selection": "IIDMicroAccuracy",
            "algorithm_dict": None,
            "batch_size": 64,
            "hparams": None,
            "num_workers": 8,
            "wandb": False,
            # Dataset Config
            "train_size": 0.6,
            "validation_size": 0.2,
            "test_size": 0.2,
            "n_test_env": 10,
            "alpha_train": 0.25,
            "alpha_test": None,
            "pz": 0.5,
            "py": 0.5,
        }
        # Merge user-provided values
        defaults.update(kwargs)
        super().__init__(defaults)
        
    @property
    def input_shape(self):
        # no. input sentences
        if isinstance(self.text_col, str):
            input_shape = 1
        elif isinstance(self.text_col, List):
            input_shape = len(self.text_col)
        else:
            raise NotImplementedError
        return input_shape

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'TrainConfig' object has no attribute '{key}'")

    def __setattr__(self, key, value):
        # Check if the key is already a property or a real class attribute
        if key in self.__class__.__dict__ or key in self.__dict__:
            super().__setattr__(key, value)
        else:
            self[key] = value

    def __repr__(self):
        return f"TrainConfig({super().__repr__()})"


class Trainer():
    def __init__(self, config: TrainConfig = None):
        args = TrainConfig()
        if config is not None:
            args.update(config)
            if config.hparams:
                hparams = json.loads(args.hparams)
                args['hparams'] = hparams
        
        os.makedirs(args.output_dir, exist_ok=True)
        sys.stdout = misc.Tee(os.path.join(args.output_dir, 'out.txt'))
        sys.stderr = misc.Tee(os.path.join(args.output_dir, 'err.txt'))

        print("Environment:")
        print("\tPython: {}".format(sys.version.split(" ")[0]))
        print("\tPyTorch: {}".format(torch.__version__))
        print("\tCUDA: {}".format(torch.version.cuda))
        print("\tCUDNN: {}".format(torch.backends.cudnn.version()))
        print("\tNumPy: {}".format(np.__version__))

        print('Args:')
        for k, v in sorted(args.items()):
            print('\t{}: {}'.format(k, v))

        if args.hparams_seed == 0:
            hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
        else:
            hparams = hparams_registry.random_hparams(args.algorithm, args.dataset,
                misc.seed_hash(args.hparams_seed, args.trial_seed))
        if args.hparams:
            hparams.update(args.hparams)
        self.args = args
        self.hparams = hparams

    def train_and_debias(self, data: ProvenanceShiftDataset):
        args = self.args
        hparams = self.hparams
        if any([args.n_test_env, args.alpha_train, args.alpha_test, args.pz, args.py]):
            train_df, val_df, test_df, test_ids = data.alpha_split(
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
            train_df, val_df, test_df = data.alpha_split(
                                                    train_size=args.train_size,
                                                    validation_size=args.validation_size,
                                                    test_size=args.test_size
                                                    )
            test_ids = None
        
        # Pass dataset info
        args.update({'text_col': data.text_col,
                'label_col': data.label_col,
                'domain_col': data.attribute_col,
                'num_classes': data.n_label,
                'num_domain': data.n_label})
        hparams["model_id"] = args.model_id

        if args.wandb:
            run = wandb.init(
                name=args.algorithm + '_' + args.dataset+ '_' + args.hparams_seed,
                config=args
            )

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        in_splits = []
        out_splits = []

        # Params passing for two stage methods
        if args.algorithm in ["JTT", "DFR"]:
            hparams['steps'] = args.steps
        
        # Dataset sampling before training
        if args.algorithm in ["UpSampling", "DownSampling"]:
            if args.algorithm == "UpSampling":
                train_df = dataset.rebalance_attribute_label_distribution(train_df, args.domain_col, args.label_col, "up_sampling")
            else:
                train_df = dataset.rebalance_attribute_label_distribution(train_df, args.domain_col, args.label_col, "down_sampling")
        
        if args.algorithm in ["DFR"]:
            # Concat balaced subsets to the df as envs in the 2nd stage
            train_df = dataset.concat_balanced_subset(train_df, args.domain_col, args.label_col)
            val_df = dataset.concat_balanced_subset(val_df, args.domain_col, args.label_col)
        
        train_domain_names = sorted(train_df[args.domain_col].unique(), key=misc.sort_key)
        val_domain_names = sorted(val_df[args.domain_col].unique(), key=misc.sort_key)

        for domain in train_domain_names:
            train_df_domain = train_df[train_df[args.domain_col] == domain]
            dataset_in = dataset.Textdataset(train_df_domain[args.text_col], train_df_domain[args.label_col], args.model_id)
            in_splits.append(dataset_in)
        
        for domain in val_domain_names:
            val_df_domain = val_df[val_df[args.domain_col] == domain]
            dataset_in = dataset.Textdataset(val_df_domain[args.text_col], val_df_domain[args.label_col], args.model_id)
            out_splits.append(dataset_in)


        train_loaders = [misc.InfiniteDataLoader(
            dataset=env,
            weights = None,
            batch_size=args['batch_size'],
            num_workers=args.num_workers)
            for i, env in enumerate(in_splits)
            ]
        
        eval_loaders_train = [misc.FastDataLoader(
            dataset=env,
            batch_size=args['batch_size'],
            num_workers=args.num_workers)
            for env in in_splits]
        
        eval_loaders_val = [misc.FastDataLoader(
            dataset=env,
            batch_size=args['batch_size'],
            num_workers=args.num_workers)
            for env in out_splits]


        eval_loader_names = ['env_' + str(name) + '_in'
            for name in train_domain_names]
        eval_loader_names += ['env_' + str(name)+ '_out'
            for name in val_domain_names]
        
        if test_df is not None:
            attribute_test = np.array(test_df[args.domain_col], dtype=int)
            test_dataset = dataset.Textdataset(test_df[args.text_col], test_df[args.label_col], args.model_id)
            # A dataloader without shuffle
            test_loader = DataLoader(
                dataset=test_dataset,
                batch_size=hparams['batch_size'],
                num_workers=args.num_workers,
                shuffle=False)
        else:
            test_loader = None

        algorithm_class = algorithms.get_algorithm_class(args.algorithm)
        algorithm = algorithm_class(args.input_shape, args.num_classes, args.num_domain, hparams)

        if args.algorithm_dict is not None:
            algorithm.load_state_dict(torch.load(args.algorithm_dict))

        algorithm.to(device)

        train_minibatches_iterator = zip(*train_loaders)
        checkpoint_vals = collections.defaultdict(lambda: [])

        # steps_per_epoch = min([len(env)/hparams['batch_size'] for env,_ in in_splits])
        steps_per_epoch = max([len(env)/args['batch_size'] for env in in_splits])

        n_steps = args.steps 
        checkpoint_freq = args.checkpoint_freq 

        def save_checkpoint(filename):
            if args.skip_model_save:
                return
            save_dict = {
                "args": vars(args),
                "model_num_classes": args.num_classes,
                "model_num_domains": args.num_domain,
                "model_dict": algorithm.state_dict()
            }
            torch.save(save_dict, os.path.join(args.output_dir, filename))

        start_step = 0
        last_results_keys = None
        val_metrics_optimal = -1
        step_optimal = -1
        for step in range(start_step, n_steps):
            step_start_time = time.time()
            minibatches_device = [(x.to(device), y.to(device))
                for x,y in next(train_minibatches_iterator)]

            step_vals = algorithm.update(minibatches_device)
            checkpoint_vals['step_time'].append(time.time() - step_start_time)

            for key, val in step_vals.items():
                checkpoint_vals[key].append(val)

            if (step % checkpoint_freq == 0) or (step == n_steps - 1):
                results = {
                    'step': step,
                    'epoch': step / steps_per_epoch,
                }

                for key, val in checkpoint_vals.items():
                    results[key] = np.mean(val)

                # evals = zip(eval_loader_names, eval_loaders)
                # for name, loader in evals:
                #     acc = misc.accuracy(algorithm, loader, None, device)
                #     results[name+'_acc'] = acc

                label_train, logits_train = [], []
                attribute_train = []
                for env_i, loader in enumerate(eval_loaders_train):
                    logits, labels = misc.get_prediction(algorithm, loader, device)
                    logits_train.append(logits)
                    label_train.append(labels)
                    attribute_train.extend([env_i for _ in range(len(logits))])
                attribute_train = np.array(attribute_train)
                logits_train = torch.cat(logits_train, dim=0)
                label_train = torch.cat(label_train, dim=0)
                train_results =  misc.evaluate_tokenization(
                                            logits=logits_train, 
                                            labels=label_train, 
                                            attributes=attribute_train, 
                                            num_classes=args.num_classes,
                                            loader_name="train",
                                            device=device)
                
                label_val, logits_val = [], []
                attribute_val = []
                for env_i, loader in enumerate(eval_loaders_val):
                    logits, labels = misc.get_prediction(algorithm, loader, device)
                    logits_val.append(logits)
                    label_val.append(labels)
                    attribute_val.extend([env_i for _ in range(len(logits))])
                attribute_val = np.array(attribute_val)
                logits_val = torch.cat(logits_val, dim=0)
                label_val = torch.cat(label_val, dim=0)
                val_results =  misc.evaluate_tokenization( 
                                            logits=logits_val, 
                                            labels=label_val, 
                                            attributes=attribute_val, 
                                            num_classes=args.num_classes,
                                            loader_name="val",
                                            device=device)
                results.update(train_results)
                results.update(val_results)

                results['mem_gb'] = torch.cuda.max_memory_allocated() / (1024.*1024.*1024.)

                results_keys = sorted(results.keys(), key=misc.sort_key)
                results_keys = [
                    x for x in results_keys 
                    if ("train" not in x and "val" not in x) or x.endswith("acc")
                ]
                if results_keys != last_results_keys:
                    misc.print_row(results_keys, colwidth=12)
                    last_results_keys = results_keys
                misc.print_row([results[key] for key in results_keys],
                    colwidth=12)

                results.update({
                    'args': args
                })

                if test_loader:
                    logits, labels = misc.get_prediction(algorithm, test_loader, device)
                    for i, test_id in enumerate(test_ids):
                        test_results =  misc.evaluate_tokenization(ids=test_id, 
                                                                logits=logits, 
                                                                labels=labels, 
                                                                attributes=attribute_test, 
                                                                num_classes=args.num_classes,
                                                                loader_name=f"test{i}",
                                                                device=device)
                        results.update(test_results)
                if args.wandb:
                    wandb_results = results
                    wandb_results.pop("args")
                    wandb_results.pop("hparams")
                    run.log(results, step=step)

                # Model Selection
                # Exclude metrics of balanced subse. Use native training set.
                # In domain validation micro-average accuracy
                if args.model_selection == "IIDMicroAccuracy":
                    pattern = re.compile(r'^(?=.*out_acc)(?!.*_b_).*$')
                    val_metrics = np.mean([v for k, v in results.items() if pattern.match(k)])
                # In domain validation worst accuracy
                elif args.model_selection == "IIDWorstAccuracy":
                    pattern = re.compile(r'^(?=.*out_acc)(?!.*_b_).*$')
                    val_metrics = np.min([v for k, v in results.items() if pattern.match(k)])
                else:
                    raise NotImplementedError
                if val_metrics_optimal < val_metrics:
                    save_checkpoint(args.algorithm + '_checkpoint_optimal.pkl')
                    val_metrics_optimal = val_metrics
                    step_optimal = step


                epochs_path = os.path.join(args.output_dir, 'results.jsonl')
                with open(epochs_path, 'a') as f:
                    f.write(json.dumps(results, sort_keys=True) + "\n")

                algorithm_dict = algorithm.state_dict()
                start_step = step + 1
                checkpoint_vals = collections.defaultdict(lambda: [])


        save_checkpoint(args.algorithm + '_checkpoint_last.pkl')
        print("Selection Criteria: " + args.model_selection)
        print("Optimal Step: " + str(step_optimal))
    
    def predict_proba(self, test_df):
        args = self.args
        hparams = self.hparams

        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        algorithm_class = algorithms.get_algorithm_class(args.algorithm)
        algorithm = algorithm_class(args.input_shape, args.num_classes, args.num_domain, hparams)
        model_dict = torch.load(os.path.join(args.output_dir, args.algorithm + '_checkpoint_optimal.pkl'))

        state_dict = {}
        for k, v in model_dict['model_dict'].items():
            if args.algorithm == "GroupDRO" and k == 'q':
                continue
            elif args.algorithm == "Fish" and not k.startswith("network.net"):
                continue
            elif k.startswith(args.algorithm + "."):
                new_k = k[len(args.algorithm + 1):]  # remove the prefix
            else:
                new_k = k
            state_dict[new_k] = v
        algorithm.load_state_dict(state_dict)
        algorithm.to(device)

        dataset_test = dataset.Textdataset(test_df[args.text_col], test_df[args.label_col], args.model_id)

        test_loader = DataLoader(
            dataset=dataset_test,
            batch_size=64,
            num_workers=args.num_workers,
            shuffle=False)
        
        all_logits = []
        all_labels = []
        algorithm.eval()
        with torch.no_grad():
            for x, label in test_loader:
                x = x.to(device)
                p = algorithm.predict(x)
                all_logits.append(p)
                all_labels.append(label)
        all_logits = torch.cat(all_logits, dim=0)[:,1].cpu().numpy()
        all_probs = 1 / (1 + np.exp(-all_logits))
        all_labels = torch.cat(all_labels, dim=0).cpu().numpy().ravel()
        return all_probs