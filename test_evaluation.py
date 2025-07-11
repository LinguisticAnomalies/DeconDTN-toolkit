from DeconT.models.statistical.backdoor import BackDoorAdjust
from DeconT.evaluation.shift_eval import ShiftEval
from DeconT.preprocessing.data_generator import cf_split_fixed_train
from transformers import  AutoModelForSequenceClassification



model = BackDoorAdjust(
    label="target",
    domain_col="confounder",
    txt_col="text",
    transform="Sentence-BERT",
)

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

model.train_and_debias(train_df, backdoor=True)

evaluator = ShiftEval(
    model = model,
    label_col="target",
    confounder_col="confounder",
    alpha_train=alpha_train
)
print(evaluator.eval(test_series, output_figs=True))








