import sys
import itertools
from tqdm.auto import tqdm
import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import datasets
from contextlib import nullcontext
import torch
from torch import nn
from transformers import (
    Trainer,
    TrainingArguments,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainerCallback,
    default_data_collator,
)


sys.path.append("../src")
sys.path.append("../config")

from DeconT.confounding_shift.utils import create_mix
from DeconT.confounding_shift.algorithms.hidden_state import load_data, get_output_dir, train_config, datasets_loader


## Predict General Config
model_name = "roberta-base"
mntdir = "/mnt_data/"
dataset = "HateSpeech"
c = {
    "n_train": 800,
    "n_test": 200,
    "n_z0_pos_train": 40,
    "n_z0_neg_train": 360,
    "n_z0_pos_test": 30,
    "n_z0_neg_test": 70,
    "n_z1_pos_train": 200,
    "n_z1_neg_train": 200,
    "n_z1_pos_test": 30,
    "n_z1_neg_test": 70,
    "mix_param_dict": {
        "p_pos_train_z0": 0.1,
        "p_pos_train_z1": 0.5,
        "p_pos_train": 0.3,
        "p_pos_test": 0.3,
        "p_mix_z0": 0.5,
        "p_mix_z1": 0.5,
        "alpha_train": 5.0,
        "alpha_test": 1.0,
        "p_pos_test_z0": 0.3,
        "p_pos_test_z1": 0.3,
        "C_y": 0.3,
        "C_z": 0.5,
        "C_y_test": 0.3,
    },
}


####### Predict Target
toPredict = "Target"
df0, df1, df_split_label, label2id, id2label, dataset_config = load_data(
    dataset="dataset", toPredict=toPredict, reverseLabel=False, mntdir=mntdir
)

globalconfig = train_config()
globalconfig.output_dir = get_output_dir(
    model_name,
    mntdir,
    dataset,
    toPredict=toPredict,
    reverseLabel=False,
    nTest=200,
    CombinationIdx=566,
)

print("Balanced? Check setting....")
print(c)
dfs = create_mix(
    df0=df0,
    df1=df1,
    target=df_split_label,
    setting=c,
    sample=False,
    # seed=random.randint(0,1000),
    seed=222,
)

tokenized_train = datasets_loader(dfs["train"])
tokenized_test = datasets_loader(dfs["test"])


## Initialize model
torch.manual_seed(222)
torch.cuda.manual_seed(222)
torch.cuda.manual_seed_all(222)

model = AutoModelForSequenceClassification.from_pretrained(
    globalconfig.model_name,
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id,
    use_safetensors=False,
)


model.train()


config = {
    "learning_rate": globalconfig.lr,
    "num_train_epochs": globalconfig.num_train_epochs,
    "gradient_accumulation_steps": 2,
    "per_device_train_batch_size": globalconfig.per_device_train_batch_size,
    "per_device_eval_batch_size": globalconfig.per_device_eval_batch_size,
    "gradient_checkpointing": False,
    "warmup_ratio": globalconfig.warmup_ratio,
}


# Define training args
training_args = TrainingArguments(
    output_dir=globalconfig.output_dir,
    overwrite_output_dir=True,
    logging_dir=f"{globalconfig.output_dir}/logs",
    logging_strategy="steps",
    logging_steps=10,
    save_strategy="no",
    optim="adamw_torch",
    max_steps=-1,
    **{k: v for k, v in config.items()},
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    data_collator=default_data_collator,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics_twoLevels,
    callbacks=[profiler_callback] if enable_profiler else [],
)

# Start training
ret_train = trainer.train()
ret_eval = trainer.evaluate()

# save metrics
ret = c
ret.update(ret_eval)
ret.update(ret_train.metrics)
trainer.save_metrics(split="all", metrics=ret)

ret_code = 1

model.save_pretrained(globalconfig.output_dir)

####### Predict Source


####### Predict Reverse Source
