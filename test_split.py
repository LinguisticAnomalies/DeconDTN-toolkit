from DeconT.preprocessing.data_generator import cf_train_test_split, cf_split_fixed_train
alpha_train = 0.25
train_df, eval_df, test_df = cf_train_test_split(
    data_name="shac",
    alpha_train=alpha_train,
    alpha_test=None,
    test_size=300,
    pz=0.5,
    py=0.5,
    random_state=2025,
    validation_size=120,
    min_samples=1,
    verbose=True,
)

