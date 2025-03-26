import sys
import os

# Get the parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from DeconT.preprocessing import load_HateSpeech_dynGen, load_HateSpeech_wsf
from DeconT.preprocessing import load_cd
from DeconT.confounding_shift.utils import create_mix

from DeconT.confounding_shift.algorithms.statistical import RegressionModel

import pandas as pd
import numpy as np
import os

# %%
#### Load & Process Data
df_dynGen = load_HateSpeech_dynGen(
    file="../test/data/HateSpeech/Dynamically Generated Hate Dataset v0.2.3.csv",
)

df_wsf = load_HateSpeech_wsf(
    file="../test/data/HateSpeech/hate-speech-dataset/all_files/",
    annotation_file="../test/data/HateSpeech/hate-speech-dataset/annotations_metadata.csv",
)


# %%
df0 = df_dynGen
df1 = df_wsf

# %%
#### Specify Data Specs
label_main_binary = "label_binary"
z_category = ["dynGen", "wsf"]
y_Categories = [0, 1]
txt_col = "text"
domain_col = "dfSource"

ssid_col = "ssid"

# %%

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

# %%
dfs = create_mix(
    df0=df0,
    df1=df1,
    target=label_main_binary,
    setting=c,
    sample=False,
    # seed=random.randint(0,1000),
    seed=222,
)

# %%
#### Model Init

model = RegressionModel(
    train_df=dfs["train"],
    label=label_main_binary,
    z_category=z_category,
    y_Categories=y_Categories,
    domain_col=domain_col,
    txt_col=txt_col,
    v=10,
    transform="binaryUnigram",
)
# %%

#### Model Train
model.train()

# %%

#### Model Predictions
array_df0_pred = model.predict(test_df=df0)
array_df1_pred = model.predict(test_df=df1)


# %%
df0_pred_nobackdoor = pd.concat(
    [
        df0[ssid_col],
        df0[label_main_binary],
        df0[domain_col],
        pd.DataFrame(array_df0_pred["probs_noBackdoor"]),
    ],
    axis=1,
    ignore_index=True,
)
df0_pred_nobackdoor.columns = [
    ssid_col,
    label_main_binary,
    domain_col,
    "ycat_0",
    "ycat_1",
]

df1_pred_nobackdoor = pd.concat(
    [
        df1[ssid_col],
        df1[label_main_binary],
        df1[domain_col],
        pd.DataFrame(array_df1_pred["probs_noBackdoor"]),
    ],
    axis=1,
    ignore_index=True,
)
df1_pred_nobackdoor.columns = [
    ssid_col,
    label_main_binary,
    domain_col,
    "ycat_0",
    "ycat_1",
]

df0_pred_backdoor = pd.concat(
    [
        df0[ssid_col],
        df0[label_main_binary],
        df0[domain_col],
        pd.DataFrame(array_df0_pred["probs_noBackdoor"]),
    ],
    axis=1,
    ignore_index=True,
)
df0_pred_backdoor.columns = [
    ssid_col,
    label_main_binary,
    domain_col,
    "ycat_0",
    "ycat_1",
]

df1_pred_backdoor = pd.concat(
    [
        df1[ssid_col],
        df1[label_main_binary],
        df1[domain_col],
        pd.DataFrame(array_df1_pred["probs_noBackdoor"]),
    ],
    axis=1,
    ignore_index=True,
)
df1_pred_backdoor.columns = [
    ssid_col,
    label_main_binary,
    domain_col,
    "ycat_0",
    "ycat_1",
]
# %%
#### Save Predictions
outdir = "../test/output/BackdoorAdjustment/"
os.makedirs(outdir, exist_ok=True)

df0_pred_nobackdoor.to_csv(f"{outdir}/HateSpeech_noBackdoor_df0.csv")
df1_pred_nobackdoor.to_csv(f"{outdir}/HateSpeech_noBackdoor_df1.csv")

df0_pred_backdoor.to_csv(f"{outdir}/HateSpeech_Backdoor_df0.csv")
df1_pred_backdoor.to_csv(f"{outdir}/HateSpeech_Backdoor_df1.csv")


# %%
########################
#### Full Eval
########################
from DeconT.confounding_shift.evaluations import FullEval

# %%
outdir = "../test/output/BackdoorAdjustment/"
df0_pred_nobackdoor = pd.read_csv(f"{outdir}/HateSpeech_noBackdoor_df0.csv")
df1_pred_nobackdoor = pd.read_csv(f"{outdir}/HateSpeech_noBackdoor_df1.csv")

# %%
### Filter out used ones
df0_pred_nobackdoor = df0_pred_nobackdoor[
    ~df0_pred_nobackdoor[ssid_col].isin(dfs["train"][ssid_col])
].reset_index(drop=True)

df1_pred_nobackdoor = df1_pred_nobackdoor[
    ~df1_pred_nobackdoor[ssid_col].isin(dfs["train"][ssid_col])
].reset_index(drop=True)


# %%
p_pos_train_z0_ls = np.arange(0, 1, 0.1)
p_pos_train_z1_ls = np.arange(0, 1, 0.1)
p_mix_z1_ls = np.arange(0, 1, 0.1)


# %%
fullEval = FullEval(
    df0=df0_pred_nobackdoor,
    df1=df1_pred_nobackdoor,
    domain_col=domain_col,
    z_Categories=z_category,
    p_pos_train_z0_ls=p_pos_train_z0_ls,
    p_pos_train_z1_ls=p_pos_train_z1_ls,
    p_mix_z1_ls=p_mix_z1_ls,
    n_test=200,
    label=label_main_binary,
    train_test_ratio=4,
)


# %%
df_results = fullEval.doEval(logfile="../test/log.txt")

# %%
hate_speech_path = '../test/output/Results/HateSpeech'
if not os.path.exists(hate_speech_path):
    os.makedirs(hate_speech_path)
df_results.to_csv("../test/output/Results/HateSpeech/noBackdoor.csv")


# %%
df_results = pd.read_csv("../test/output/Results/HateSpeech/noBackdoor.csv")
# %%
from DeconT.confounding_shift.utils import get_coefLog10

#%%
#### Use results to calculate coef

#### The training set is fixed.
#### Only check C_y = 0.5 & C_z=0.5
ylabel_toPlot = "auprc_weightsEdited"

_df = df_results.copy()
_df['alpha_train'] = _df['alpha_train'].round(4)


_df['C_y'] = _df['C_y'].round(4)


_df = _df.query("C_y.isin([0.5])")
_df = _df.query("C_z.isin([0.5])")


for item in _df.groupby("C_y"):
    # item[1] is a grouped data frame

    coef = get_coefLog10(
        x=list(item[1]["alpha_test"]), y=list(item[1][ylabel_toPlot])
    )

    print(coef[0])
