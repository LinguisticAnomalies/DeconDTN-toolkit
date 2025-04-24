from DeconT.confounding_shift.utils import create_mix
from DeconT.preprocessing import load_HateSpeech_dynGen, load_HateSpeech_wsf
from DeconT.preprocessing import load_cd

import pandas as pd
import numpy as np
import os

import datasets
from DeconT.confounding_shift.algorithms.hidden_state import RoBERTaModel



######## To Predict Target
#### Load & Process Data
df_dynGen = load_HateSpeech_dynGen(
    file="../test/data/HateSpeech/Dynamically Generated Hate Dataset v0.2.3.csv",
)

df_wsf = load_HateSpeech_wsf(
    file="../test/data/HateSpeech/hate-speech-dataset/all_files/",
    annotation_file="../test/data/HateSpeech/hate-speech-dataset/annotations_metadata.csv",
)

label = "label"
df_split_label = "label_binary" if args.toPredict == "Target" else "target_binary"

df0 = df_dynGen
df1 = df_wsf


#### Specify Data Specs
label_main_binary = "label_binary"
z_category = ["dynGen", "wsf"]
y_Categories = [0, 1]
txt_col = "text"
domain_col = "dfSource"

ssid_col = "ssid"


#### Specify Training Specs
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


dfs = create_mix(
    df0=df0,
    df1=df1,
    target=df_split_label,
    setting=c,
    sample=False,
    # seed=random.randint(0,1000),
    seed=222,
)



##### Dataset Loader and Tokenizer
def preprocess_function(examples):
    # tokenize
    ret = model.tokenizer(
        examples[txt_col],
        return_tensors="pt",
        max_length=model.globalconfig.max_seq_length,
        padding="max_length",
        truncation=True,
    ).to(model.globalconfig.device)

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


##### Experiment - ONLY One Setting

model = RoBERTaModel(
    model_name="roberta-base",
    y_Categories=y_Categories,
    toPredict="Target",
    batchSize=4,
    device="cuda",
    random_seed=222,
)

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


model.train(
    tokenized_train=tokenized_train,
    tokenized_test=tokenized_test,
    outputdir="../test/output/Results/TaskVector/HateSpeech/RoBERTa/",
    save_model=True,
)






####### To Predict Source
