from DeconT.models.statistical.backdoor import BackDoorAdjust
from DeconT.evaluation.shift_eval import ShiftEval
from DeconT.preprocessing.data_generator import cf_split_fixed_train
from DeconT.models.filters.weights_filter import DualFilter


import argparse




def main(args):
    alpha_train = 0.25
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
    if args.model_type == "backdoor":
        model = BackDoorAdjust(
            label="target",
            domain_col="confounder",
            txt_col="text",
            transform="Sentence-BERT",
        )
    
        model.train_and_debias(train_df, backdoor=True)
    
    elif args.model_type == "dual_filter":
        model = DualFilter("bert-base-uncased")

        model.train_and_debias(train_df, val_df, num_epochs=1,
                    mask_ratio=0.15, mask_type = 'A')
       

    evaluator = ShiftEval(
        model = model,
        label_col="target",
        confounder_col="confounder",
        alpha_train=alpha_train
    )
    print(evaluator.eval(test_series, output_figs=True))
        

if __name__ == "__main__":

    argparser = argparse.ArgumentParser()
    argparser.add_argument("--model_type", type=str, default='backdoor')


    args = argparser.parse_args()

    
    main(args)
    








