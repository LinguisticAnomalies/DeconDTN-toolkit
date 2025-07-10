from DeconT.preprocessing.data_generator import cf_train_test_split, cf_split_fixed_train

train_df, val_df, test_df = cf_train_test_split(
    data_name="pitts",
    train_pos_z0=0.2,
    train_pos_z1=0.8,
    alpha_test=0.25,
    test_size=150,
    pz=0.5,
    random_state=2025,
    validation_size=100,
    min_samples=10,
    verbose=True
)


train_df, val_df, test_series = cf_split_fixed_train(
    data_name="pitts",
    train_pos_z0=0.2,
    train_pos_z1=0.8,
    alpha_test=None,
    test_size=300,
    pz=0.5,
    num_test_alphas=5,
    random_state=2025,
    validation_size=120,
    min_samples=10,
    verbose=True,
)
