# %%
from DeconT.preprocessing import load_HateSpeech_dynGen, load_HateSpeech_wsf
from DeconT.preprocessing import load_cd
from DeconT.confounding_shift.utils import create_mix

from DeconT.confounding_shift.algorithms.statistical import RegressionModel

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

#### Specify Data Specs
label_main_binary = "label_binary"
z_category = ["dynGen", "wsf"]
y_Categories = [0, 1]
txt_col = "text"
domain_col = "dfSource"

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
model.train(output_dir="../test/output")

# %%

#### Model Eval
df_pred_noBackdoor = model.predict(test_df=dfs["test"], adjust_mode="noBackdoor")
df_pred_Backdoor = model.predict(test_df=dfs["test"], adjust_mode="Backdoor")
