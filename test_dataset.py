from DeconT.models.statistical.backdoor import BackDoorAdjust
from DeconT.evaluation.shift_eval import ShiftEval
from DeconT.preprocessing.data_generator import cf_split_fixed_train
from DeconT.models.filters.weights_filter import DualFilter
from DeconT.models.domainbed.trainer import TrainConfig, Trainer
import time
import argparse
from DeconT.preprocessing import datasets




def main(args):
    alpha_train = 0.25

    # --- Origin version ---
    current_time = time.time()
    train_df, val_df, test_series = cf_split_fixed_train(
        data_name="shac",
        alpha_train=alpha_train,
        test_size=300,
        pz=0.5,
        py=0.5,
        random_state=2025,
        validation_size=120,
        min_samples=1,
        verbose=True,
    )
    process_time = time.time()
    print("Process Time: ", process_time - current_time)
    current_time = process_time
    print('-' * 40)
    print('-' * 40)


    # --- Refactored version ---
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
        random_state=2025,
        verbose=True)
    
    process_time = time.time()
    print("Process Time: ", process_time - current_time)
    print('-' * 40)
    print('-' * 40)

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
        verbose=True,)
    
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
    argparser.add_argument("--algorithm", type=str, default='backdoor')
    argparser.add_argument("--model_id", type=str, default='google-bert/bert-base-uncased')
    argparser.add_argument('--hparams', type=str, help='JSON-serialized hparams dict', default="")
    argparser.add_argument('--dataset', type=str, default="SHAC_test")
    argparser.add_argument('--data_dir', type=str, default="")

    args = argparser.parse_args()

    
    main(args)
    








