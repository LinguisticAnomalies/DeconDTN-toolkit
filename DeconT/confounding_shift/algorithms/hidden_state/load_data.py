import os
import sys
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.metrics import average_precision_score

import torch
from torch import nn
from transformers import (
    Trainer,
    TrainingArguments,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    default_data_collator,
)

# Local imports (make sure these are in your PYTHONPATH or adjust accordingly)
sys.path.append("../src")
sys.path.append("../config")

from utils import number_split, create_mix
from DeconT.preprocessing.process_HateSpeech import load_HateSpeech_dynGen, load_HateSpeech_wsf
from DeconT.preprocessing.process_SHAC import load_process_SHAC
from DeconT.preprocessing.process_CD import load_cd
# from sampling_numbers import HateSpeech_DICT, SHAC_DICT, CD_DICT




##### Dataset Loader and Tokenizer
def preprocess_function(examples):
    # tokenize
    ret = model.tokenizer(
        examples[txt_col],
        return_tensors="pt",
        max_length=model.globalconfig.max_seq_length,
        padding="max_length",
        truncation=True,
    ).to(globalconfig.device)

    return ret


def datasets_loader(df):
    # from pandas df to Dataset & tokenize
    ret_datasets = datasets.Dataset.from_pandas(
        df[[txt_col, "dfSource", "label_binary"]]
        .rename(columns={"label_binary": "label"})
        .reset_index(drop=True)
    )
    ret_tokenized = ret_datasets.map(preprocess_function, batched=True)

    return ret_tokenized


def get_dataset_config(dataset):
    configs = {
        "SHAC": {
            "z_category": ["uw", "mimic"],
            "y_Categories": ["False", "True"],
            "txt_col": "text",
            "domain_col": "location",
        },
        "HateSpeech": {
            "z_category": ["dynGen", "wsf"],
            "y_Categories": [0, 1],
            "txt_col": "text",
            "domain_col": "dfSource",
        },
        "CD": {
            "z_category": ["avh", "r56"],
            "y_Categories": [0, 1],
            "txt_col": "text",
            "domain_col": "dfSource",
        },
    }
    return configs.get(dataset)


def reverse_if_needed(z_category, reverse_flag):
    return list(reversed(z_category)) if reverse_flag else z_category


def get_label_mapping(labels):
    return {label: idx for idx, label in enumerate(labels)}, {
        idx: label for idx, label in enumerate(labels)
    }


def load_and_process_data(dataset, toPredict, label2id):
    dataset = dataset
    to_predict = toPredict
    domain_col = get_dataset_config(dataset)["domain_col"]

    if dataset == "SHAC":
        df = load_process_SHAC(replaceNA="all")
        if to_predict == "Target":
            df["label_binary"] = df["Drug"].notnull().astype(int)
        else:
            df["label_binary"] = df[domain_col].map(label2id)
        df["dfSource"] = df[domain_col]
        df0 = df.query("location == 'uw'").reset_index(drop=True)
        df1 = df.query("location == 'mimic'").reset_index(drop=True)

    elif dataset == "HateSpeech":
        df0, df1 = load_HateSpeech_dynGen(), load_HateSpeech_wsf()
        for d in (df0, df1):
            d.rename(columns={"label_binary": "target_binary"}, inplace=True)
            d["label_binary"] = (
                d[domain_col].map(label2id) if to_predict == "Source" else d["label"]
            )

    elif dataset == "CD":
        all_data = load_cd()
        df0, df1 = all_data["avh"], all_data["r56"]
        for d in (df0, df1):
            d.rename(columns={"label_binary": "target_binary"}, inplace=True)
            d["label_binary"] = (
                d[domain_col].map(label2id) if to_predict == "Source" else d["label"]
            )

    else:
        raise ValueError("Unsupported dataset")

    return df0, df1


def get_output_dir(
    model_name,
    mntdir,
    dataset,
    toPredict,
    reverseLabel=False,
    nTest=200,
    CombinationIdx=566,
):
    base_dir = f"{mntdir}/{model_name}_{dataset}/n{nTest}"
    if toPredict == "Target":
        return f"{base_dir}/set-{CombinationIdx}-epoch{globalconfig.num_train_epochs}"
    else:
        prefix = "Reverse-Source" if reverseLabel else "Source"
        return f"{base_dir}/{prefix}-set-{CombinationIdx}-epoch{globalconfig.num_train_epochs}"


def load_data(dataset, toPredict="Target", reverseLabel=False, mntdir="/mnt_data/"):
    config = get_dataset_config(dataset)
    z_category = reverse_if_needed(
        config["z_category"], reverseLabel if toPredict == "Source" else False
    )
    y_Categories = config["y_Categories"]
    domain_col = config["domain_col"]

    label_vals = y_Categories if toPredict == "Target" else z_category
    label2id, id2label = get_label_mapping(label_vals)

    df0, df1 = load_and_process_data(
        dataset=dataset, toPredict=toPredict, label2id=label2id
    )

    if dataset == "SHAC":
        df_split_label = "Drug"
    elif dataset == "HateSpeech":
        df_split_label = "label_binary" if toPredict == "Target" else "target_binary"
    elif dataset == "CD":
        df_split_label = "label_binary" if toPredict == "Target" else "target_binary"
    else:
        raise ValueError("Unsupported dataset")

    return df0, df1, df_split_label, label2id, id2label, config


