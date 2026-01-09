import time
import argparse
from DeconT.preprocessing import datasets


def main(args):
    alpha_train = 0.25

    if args.dataset in vars(datasets):
        dataset = vars(datasets)[args.dataset](root=args.data_dir)
    else:
        raise NotImplementedError
    
    # Or can be loaded using
    # dataset = datasets.SHAC_test(root=None)
    
    # w/ sampling params
    # Demo 1: proportion-based spliting
    # A greedy sampling strategy while preserving the proportion of train-val-test size
    train_df, val_df, test_df, test_ids = dataset.alpha_split(
        alpha_train=alpha_train,
        train_size=0.7,
        validation_size=0.1,
        test_size=0.2,
        pz=0.5,
        py=0.5,
        random_state=2026,
        verbose=True)

    # assert len(val_df) / 0.1 == len(train_df) / 0.7
    # assert len(test_ids) > 0
    # for test_id in test_ids:
    #     assert len(test_df.loc[test_id]) / 0.2 == len(train_df) / 0.7
    #     assert len(test_df.loc[test_id]) / 0.2 == len(val_df) / 0.1

    # Demo 2: size-based spliting
    # Sampling parameters with sufficient samples
    # Return exact samples following the target distribution
    train_df, val_df, test_df, test_ids = dataset.alpha_split(
        alpha_train=alpha_train,
        train_size=500, # replace the proportion with a sample size here
        validation_size=120,
        test_size=300,
        pz=0.5,
        py=0.5,
        random_state=2025,
        verbose=True)
    
    assert len(train_df) == 500
    assert len(val_df) == 120
    for test_id in test_ids:
        assert len(test_df.loc[test_id]) == 300
    
    # Demo 3: size-based spliting
    # Sampling parameters with insufficient samples
    # A greedy sampling strategy while preserving the proportion of train-val-test size
    train_df, val_df, test_df, test_ids = dataset.alpha_split(
        alpha_train=alpha_train,
        train_size=7000, # replace the proportion with an excessive sample size here
        test_size=2000,
        pz=0.5,
        py=0.5,
        random_state=2025,
        validation_size=1000,
        verbose=True)
    
    # w/o sampling params
    # Demo 4: size-based spliting
    # preserve the train and test set without sampling
    train_df, val_df, test_df = dataset.alpha_split(
        train_size=500, # remove sampling params here
        test_size=300,
        random_state=2025,
        validation_size=120,
        verbose=True)
    

if __name__ == "__main__":

    argparser = argparse.ArgumentParser()
    argparser.add_argument('--dataset', type=str, default="SHAC_test")
    argparser.add_argument('--data_dir', type=str, default="")

    args = argparser.parse_args()

    
    main(args)
    








