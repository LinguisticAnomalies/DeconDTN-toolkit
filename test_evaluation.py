from DeconT.models.statistical.backdoor import BackDoorAdjust
from DeconT.evaluation.shift_eval import ShiftEval
from DeconT.preprocessing.data_generator import cf_split_fixed_train
from DeconT.models.filters.weights_filter import DualFilter
from DeconT.models.domainbed.trainer import TrainConfig, Trainer
import json
import argparse
from DeconT.preprocessing import datasets


def main(args):
    alpha_train = 0.25
    if args.dataset in vars(datasets):
        dataset = vars(datasets)[args.dataset](root=args.data_dir)
    else:
        raise NotImplementedError

    train_df, val_df, test_df, test_ids = dataset.alpha_split(alpha_train=alpha_train,
                                                              train_size=0.7,
                                                              validation_size=0.1,
                                                              test_size=0.2,
                                                              pz=0.5,
                                                              py=0.5,
                                                              random_state=2025,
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
        config.update({'text_col': dataset.text_col,
                       'label_col': dataset.label_col,
                      'domain_col': dataset.attribute_col})
        hparams = {}
        if hparams:
            hparams = json.loads(args.hparams)
        hparams["model_id"] = args.model_id
        config['hparams'] = hparams
        model = Trainer(config=config)
        model.train_and_debias(train_df, val_df, test_df, test_ids)

    evaluator = ShiftEval(
        model=model,
        label_col=dataset.label_col,
        confounder_col=dataset.attribute_col,
        alpha_train=alpha_train
    )
    print(evaluator.eval(test_df, test_ids, output_figs=True))


if __name__ == "__main__":

    argparser = argparse.ArgumentParser()
    argparser.add_argument("--algorithm", type=str, default='ERM')
    argparser.add_argument("--model_id", type=str,
                           default='google-bert/bert-base-uncased')
    argparser.add_argument('--hparams', type=str,
                           help='JSON-serialized hparams dict', default="")
    argparser.add_argument('--dataset', type=str, default="SHAC_test")
    argparser.add_argument('--data_dir', type=str, default="")

    args = argparser.parse_args()

    main(args)
