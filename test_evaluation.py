from DeconT.models.statistical.backdoor import BackDoorAdjust
from DeconT.evaluation.shift_eval import ShiftEval
from DeconT.preprocessing.data_generator import cf_split_fixed_train
from transformers import  AutoModelForSequenceClassification



model = BackDoorAdjust(
    label="target",
    domain_col="confounder",
    txt_col="text",
    transform="binaryUnigram",
)



train_df, val_df, test_series = cf_split_fixed_train(
    data_name="shac",
    train_pos_z0=0.8,
    train_pos_z1=0.2,
    alpha_test=None,
    test_size=300,
    pz=0.5,
    num_test_alphas=5,
    random_state=2025,
    validation_size=120,
    min_samples=10,
    verbose=True,
)

model.train_and_debias(train_df, backdoor=True)

evaluator = ShiftEval(
    model = model,
    label_col="target",
    confounder_col="confounder"
)
print(evaluator.eval(test_series, output_figs=True))








