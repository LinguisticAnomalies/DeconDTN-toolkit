from decon_dtn_toolkit.models.statistical.backdoor import BackDoorAdjust
from decon_dtn_toolkit.evaluation.shift_eval import ShiftEval
from decon_dtn_toolkit.models.filters.weights_filter import DualFilter
from decon_dtn_toolkit.models.trainer import TrainConfig, Trainer
import json
import argparse
from decon_dtn_toolkit.data import datasets


def main(args):
    alpha_train = 0.25
    if args.dataset in vars(datasets):
        dataset = vars(datasets)[args.dataset](**vars(args))
    else:
        raise NotImplementedError

    if args.algorithm == "backdoor" or  args.algorithm == "dual_filter":
        train_df, val_df, test_df, test_ids = dataset.alpha_split(
                                                            train_size=args.train_size,
                                                            validation_size=args.validation_size,
                                                            test_size=args.test_size,
                                                            n_test_env=args.n_test_env,
                                                            alpha_train=args.alpha_train,
                                                            alpha_test=args.alpha_test,
                                                            pz=args.pz,
                                                            py=args.py,
                                                            random_state=args.trial_seed,
                                                            )
    if args.algorithm == "backdoor":
        model = BackDoorAdjust(
            label=dataset.label_col,
            domain_col=dataset.attribute_col,
            txt_col=dataset.text_col,
            transform="Sentence-BERT",
        )
        model.train_and_debias(train_df, backdoor=True)

    elif args.algorithm == "dual_filter":
        model = DualFilter("bert-base-uncased")
        model.train_and_debias(train_df, val_df, num_epochs=1,
                               mask_ratio=0.15, mask_type='A')

    else:
        config = TrainConfig(**vars(args))
        model = Trainer(dataset=dataset, config=config)
        model.train()

    # evaluator = ShiftEval(
    #     model=model,
    #     label_col=dataset.label_col,
    #     confounder_col=dataset.attribute_col,
    #     alpha_train=alpha_train
    # )
    # print(evaluator.eval(test_df, test_ids, output_figs=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", type=str, default='ERM')
    parser.add_argument("--model_id", type=str,
                        default='google-bert/bert-base-uncased')
    parser.add_argument('--hparams', type=str,
                        help='JSON-serialized hparams dict', default="{}")
    parser.add_argument('--dataset', type=str, default="SHAC_test")
    parser.add_argument('--root', type=str, default="")
    parser.add_argument('--steps', type=int, default=500,
                        help='Number of steps.')
    parser.add_argument('--checkpoint_freq', type=int, default=50,
                        help='Checkpoint every N steps.')
    parser.add_argument('--output_dir', type=str, default="train_output")
    parser.add_argument('--skip_model_save', action='store_true')
    parser.add_argument('--hparams_seed', type=int, default=0,
                        help='Seed for random hparams (0 means "default hparams")')
    parser.add_argument('--trial_seed', type=int, default=0,
                        help='Trial number (used for seeding split_dataset and '
                        'random_hparams).')
    parser.add_argument('--seed', type=int, default=0,
                        help='Seed for everything else')
    parser.add_argument('--save_model_every_checkpoint', action='store_true')
    parser.add_argument('--es_criteria', type=str,
                        default="IIDWorstAccuracy")
    parser.add_argument('--es_patience', type=int,
                    default=2)
    parser.add_argument('--algorithm_dict', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--wandb', action='store_true')

    # Dataset Config
    parser.add_argument('--train_size', type=float, default=0.6)
    parser.add_argument('--validation_size', type=float, default=0.2)
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--n_test_env', type=int, default=10)
    parser.add_argument('--alpha_train', type=float, default=0.25)
    parser.add_argument('--alpha_test', type=float, default=None)
    parser.add_argument('--pz', type=float, default=0.5)
    parser.add_argument('--py', type=float, default=0.5)

    args = parser.parse_args()

    main(args)
