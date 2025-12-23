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


    # Refactored version
    if args.dataset in vars(datasets):
        dataset = vars(datasets)[args.dataset](root=args.data_dir)
    else:
        raise NotImplementedError
    
    # Or can be loaded using
    # dataset = datasets.SHAC_test(root=None)
    
    # w/ sampling params
    # conduct subsampling on train and test sets, respectively
    train_df, val_df, test_series= dataset.alpha_split(
        alpha_train=alpha_train,
        test_size=300,
        pz=0.5,
        py=0.5,
        random_state=2025,
        validation_size=120,
        verbose=True,)
    process_time = time.time()
    print("Process Time: ", process_time - current_time)
    print('-' * 40)
    print('-' * 40)
    
    # w/o sampling params
    # preserve the training set, while conducting subsampling on the test set
    train_df, val_df, test_series= dataset.alpha_split(
        test_size=300,
        random_state=2025,
        validation_size=120,
        verbose=True,)
    

if __name__ == "__main__":

    argparser = argparse.ArgumentParser()
    argparser.add_argument("--algorithm", type=str, default='backdoor')
    argparser.add_argument("--model_id", type=str, default='google-bert/bert-base-uncased')
    argparser.add_argument('--hparams', type=str, help='JSON-serialized hparams dict', default="")
    argparser.add_argument('--dataset', type=str, default="SHAC_test")
    argparser.add_argument('--data_dir', type=str, default="")

    args = argparser.parse_args()

    
    main(args)
    








