# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

"""
Run sweeps
"""

import argparse
import copy
import getpass
import hashlib
import json
import os
import random
import shutil
import time
import uuid
from typing import List, Dict

import numpy as np
import torch

from decon_dtn_toolkit.data import datasets
from decon_dtn_toolkit.models import hparams_registry
from decon_dtn_toolkit.models import algorithms
from decon_dtn_toolkit.models import misc
import subprocess

import tqdm
import shlex

def local_launcher(commands):
    """Launch commands serially on the local machine."""
    for cmd in commands:
        subprocess.call(cmd, shell=True)

def dummy_launcher(commands):
    """
    Doesn't run anything; instead, prints each command.
    Useful for testing.
    """
    for cmd in commands:
        print(f'Dummy launcher: {cmd}')

def multi_gpu_launcher(commands):
    """
    Launch commands on the local machine, using all GPUs in parallel.
    """
    print('WARNING: using experimental multi_gpu_launcher.')
    try:
        # Get list of GPUs from env, split by ',' and remove empty string ''
        # To handle the case when there is one extra comma: `CUDA_VISIBLE_DEVICES=0,1,2,3, python3 ...`
        available_gpus = [x for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x != '']
    except Exception:
        # If the env variable is not set, we use all GPUs
        available_gpus = [str(x) for x in range(torch.cuda.device_count())]
    n_gpus = len(available_gpus)
    procs_by_gpu = [None]*n_gpus

    while len(commands) > 0:
        for idx, gpu_idx in enumerate(available_gpus):
            proc = procs_by_gpu[idx]
            if (proc is None) or (proc.poll() is not None):
                # Nothing is running on this GPU; launch a command.
                cmd = commands.pop(0)
                new_proc = subprocess.Popen(
                    f'CUDA_VISIBLE_DEVICES={gpu_idx} {cmd}', shell=True)
                procs_by_gpu[idx] = new_proc
                break
        time.sleep(1)

    # Wait for the last few tasks to finish before returning
    for p in procs_by_gpu:
        if p is not None:
            p.wait()

REGISTRY = {
    'local': local_launcher,
    'dummy': dummy_launcher,
    'multi_gpu': multi_gpu_launcher
}

class Job:
    NOT_LAUNCHED = 'Not launched'
    INCOMPLETE = 'Incomplete'
    DONE = 'Done'

    def __init__(self, train_args, sweep_output_dir):
        args_str = json.dumps(train_args, sort_keys=True)
        args_hash = hashlib.md5(args_str.encode('utf-8')).hexdigest()
        self.output_dir = os.path.join(sweep_output_dir, args_hash)

        self.train_args = copy.deepcopy(train_args)
        self.train_args['output_dir'] = self.output_dir
        command = ['python', '-m', 'scripts.train']
        for k, v in sorted(self.train_args.items()):
            if isinstance(v, list):
                v = ' '.join([str(v_) for v_ in v])
                command.append(f'--{k} {v}')
            elif isinstance(v, str):
                v = shlex.quote(v)
                command.append(f'--{k} {v}')
            elif isinstance(v, bool):
                if v:
                    command.append(f'--{k}')
            elif isinstance(v, int):
                v = f"%d" % v
                command.append(f'--{k} {v}')
            elif isinstance(v, float):
                v = f"%.2f" % v
                command.append(f'--{k} {v}')
            elif isinstance(v, Dict):
                v = json.dumps(v)
                command.append(f"--{k} '{v}'")
        self.command_str = ' '.join(command)

        if os.path.exists(os.path.join(self.output_dir, 'done')):
            self.state = Job.DONE
        elif os.path.exists(self.output_dir):
            self.state = Job.INCOMPLETE
        else:
            self.state = Job.NOT_LAUNCHED

    def __str__(self):
        job_info = (self.train_args['dataset'],
            self.train_args['algorithm'],
            self.train_args['hparams_seed'])
        return '{}: {} {}'.format(
            self.state,
            self.output_dir,
            job_info)

    @staticmethod
    def launch(jobs, launcher_fn):
        print('Launching...')
        jobs = jobs.copy()
        np.random.shuffle(jobs)
        print('Making job directories:')
        for job in tqdm.tqdm(jobs, leave=False):
            os.makedirs(job.output_dir, exist_ok=True)
        commands = [job.command_str for job in jobs]
        launcher_fn(commands)
        print(f'Launched {len(jobs)} jobs!')

    @staticmethod
    def delete(jobs):
        print('Deleting...')
        for job in jobs:
            shutil.rmtree(job.output_dir)
        print(f'Deleted {len(jobs)} jobs!')


def make_args_list(n_trials: int, 
                   dataset_names: List[str], 
                   algorithms: List[str],
                   roots: List[str], 
                   n_hparams_from: int, 
                   n_hparams: int, 
                   train_args: Dict,
                   optimal_hparam: Dict = None
                   ) -> List:
    '''
    Create args of the permutation of [trial_seed, dataset, algorithm, hparams_seed].
    '''
    args_list = []
    for trial_seed in range(n_trials):
        for root, dataset in zip(roots, dataset_names):
            for algorithm in algorithms:
                for hparams_seed in range(n_hparams_from, n_hparams):
                    args = train_args.copy()
                    args['trial_seed'] = trial_seed
                    args['root'] = root
                    args['dataset'] = dataset
                    args['algorithm'] = algorithm
                    args['hparams_seed'] = hparams_seed
                    args['seed'] = misc.seed_hash(dataset,
                        algorithm, hparams_seed, trial_seed)
                    if optimal_hparam and dataset in optimal_hparam.keys() and algorithm in optimal_hparam[dataset].keys():
                        args['hparams'] = optimal_hparam[dataset][algorithm]
                    args_list.append(args)
    return args_list

def ask_for_confirmation():
    response = input('Are you sure? (y/n) ')
    if not response.lower().strip()[:1] == "y":
        print('Nevermind!')
        exit(0)

DATASETS = [d for d in datasets.DATASETS if "Debug" not in d]
SWEEP_CONFIGS = [
    'command', 
    'command_launcher', 
    'n_trials', 
    'n_hparams_from', 
    'n_hparams', 
    'skip_confirmation', 
    'datasets', 
    'roots', 
    'algorithms', 
    'optimal_hparam_dir'
    ]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run a sweep')
    # sweep config
    parser.add_argument('command', choices=['launch', 'delete_incomplete'])
    parser.add_argument('--command_launcher', type=str, required=True)
    parser.add_argument('--n_trials', type=int, default=3)
    parser.add_argument('--n_hparams_from', type=int, default=0)
    parser.add_argument('--n_hparams', type=int, default=20)
    parser.add_argument('--skip_confirmation', action='store_true')
    parser.add_argument('--datasets', nargs='+', type=str, default=DATASETS)
    parser.add_argument('--roots', nargs='+', type=str, required=True)
    parser.add_argument('--algorithms', nargs='+', type=str, default=algorithms.ALGORITHMS)
    parser.add_argument('--optimal_hparam_dir', type=str, default=None)
    
    # train config
    parser.add_argument('--skip_model_save', action='store_true')
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--hparams', type=str, default="{}")
    parser.add_argument('--checkpoint_freq', type=int, default=50,
                           help='Checkpoint every N steps.')
    parser.add_argument("--model_id", type=str,
                           default='google-bert/bert-base-uncased')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--es_criteria', type=str,
                        default="IIDWorstAccuracy")
    parser.add_argument('--es_patience', type=int,
                        default=2)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--wandb', action='store_true')

    # dataset config
    parser.add_argument('--train_size', type=float, default=0.6)
    parser.add_argument('--validation_size', type=float, default=0.2)
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--n_test_env', type=int, default=10)
    parser.add_argument('--alpha_train', type=float, default=0.25)
    parser.add_argument('--alpha_test', type=float, default=None)
    parser.add_argument('--pz', type=float, default=0.5)
    parser.add_argument('--py', type=float, default=0.5)
    args = parser.parse_args()

    
    train_args = {k: v for k, v in vars(args).items() if k not in SWEEP_CONFIGS}

    optimal_hparam = None
    if args.optimal_hparam_dir:
        with open(args.optimal_hparam_dir, 'r') as f:
            optimal_hparam = json.load(f)

    args_list = make_args_list(
        n_trials=args.n_trials,
        dataset_names=args.datasets,
        algorithms=args.algorithms,
        n_hparams_from=args.n_hparams_from,
        n_hparams=args.n_hparams,
        roots=args.roots,
        train_args=train_args,
        optimal_hparam=optimal_hparam
    )

    jobs = [Job(train_args, args.output_dir) for train_args in args_list]

    for job in jobs:
        print(job)
    print("{} jobs: {} done, {} incomplete, {} not launched.".format(
        len(jobs),
        len([j for j in jobs if j.state == Job.DONE]),
        len([j for j in jobs if j.state == Job.INCOMPLETE]),
        len([j for j in jobs if j.state == Job.NOT_LAUNCHED]))
    )

    if args.command == 'launch':
        to_launch = [j for j in jobs if j.state == Job.NOT_LAUNCHED]
        print(f'About to launch {len(to_launch)} jobs.')
        if not args.skip_confirmation:
            ask_for_confirmation()
        launcher_fn = REGISTRY[args.command_launcher]
        Job.launch(to_launch, launcher_fn)

    elif args.command == 'delete_incomplete':
        to_delete = [j for j in jobs if j.state == Job.INCOMPLETE]
        print(f'About to delete {len(to_delete)} jobs.')
        if not args.skip_confirmation:
            ask_for_confirmation()
        Job.delete(to_delete)
