import os
import json
import tqdm
import pandas as pd
import argparse


def load_records(path, depth=1):
    """
    Args:
        path: The root directory to start searching.
        depth: How many layers to descend. 
               1 = search immediate subdirectories (original behavior).
               2 = search subdirectories and their subdirectories.
    """
    records = []
    target_files = []

    # collect all valid 'results.jsonl' paths up to the specified depth
    base_sep_count = path.rstrip(os.sep).count(os.sep)
    print("retrieving records...")
    for root, dirs, files in os.walk(path):
        current_depth = root.count(os.sep) - base_sep_count
        
        if current_depth >= depth:
            # prevent os.walk from descending further
            dirs[:] = [] 
            
        if "results.jsonl" in files:
            target_files.append(os.path.join(root, "results.jsonl"))

    for file_path in tqdm.tqdm(target_files, total=len(target_files)):
        try:
            with open(file_path, "r") as f:
                for line in f:
                    # Strip newline and load
                    records.append(json.loads(line.strip()))
        except (IOError, json.JSONDecodeError):
            continue
            
    return records


def load_hparam_table(results):
    print("loading records...")
    tables = []
    for i, result in tqdm.tqdm(enumerate(results), total=len(results)):
        result = {k: v for k, v in result.items() if '_b_' not in k}
        args = result.pop('args')
        result.update(**args)
        table = pd.DataFrame([result])
        tables.append(table)
    print("processing records...")
    tables = pd.concat(tables, ignore_index=True, join='inner', axis=0)
    tables = tables.reset_index(drop=True)
    # filter the 1st stage of the 2-stage algs
    table = table[~table.apply(lambda row: 
        "first_stage_step_frac" in row["hparams"] and 
        row["step"] < row["steps"] * row["hparams"]["first_stage_step_frac"], 
        axis=1
    )]
    return tables


HPARAMS_TO_TEXT = {
    "ERM":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
    },
    "DANN":{
        "lr_d": "discriminator learning rate",
        "lr_g": "generator learning rate",
        "weight_decay": "weight decay",
        "lambda": "lambda",
        "weight_decay_d": "discriminator weight decay",
        "weight_decay_g": "generator weight decay",
        "d_steps_per_g_step": "discriminator steps",
        "mlp_width": "discriminator width",
        "mlp_depth": "discriminator depth",
        "mlp_dropout": "discriminator dropout",
        "grad_penalty": "gradient penalty",
        "beta1": r"adam $\beta_{1}$"
    },
    "CDANN":{
        "lr_d": "discriminator learning rate",
        "lr_g": "generator learning rate",
        "weight_decay": "weight decay",
        "lambda": "lambda",
        "weight_decay_d": "discriminator weight decay",
        "weight_decay_g": "generator weight decay",
        "d_steps_per_g_step": "discriminator steps",
        "mlp_width": "discriminator width",
        "mlp_depth": "discriminator depth",
        "mlp_dropout": "discriminator dropout",
        "grad_penalty": "gradient penalty",
        "beta1": r"adam $\beta_{1}$"
    },
    "Fish":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "meta_lr": "meta learning rate"
    },
    "IRM": {
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "irm_lambda": "lambda",
        "irm_penalty_anneal_iters": "iterations of penalty annealing"
    },
    "Mixup": {
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "mixup_alpha": "alpha",
        "mmd_gamma": "gamma"
    },
    "MMD": {
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "mmd_gamma": "gamma"
    },
    "CORAL": {
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "mmd_gamma": "gamma"
    },
    "MTL": {
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "mtl_ema": "exponential moving average"
    },
    "CAD":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "lmbda": "lambda",
        "temperature": "temperature"
    },
    "GroupDRO":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "groupdro_eta": "eta"
    },
    "LISA":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "LISA_alpha": "alpha",
        "LISA_p_sel": "intra-domain mixup ratio",
        "LISA_mixup_method": "mixup method",
    },
    "JTT":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "first_stage_step_frac": "first stage fraction",
        "jtt_lambda": r"lambda $l_{2}$ penalty"
    },
    "DFR":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "first_stage_step_frac": "first stage fraction",
        "dfr_reg": r"second stage $l_{2}$ penalty"
    },
    "LfF":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "first_stage_step_frac": "first stage fraction",
        "LfF_q": "amplification degree"
    },
    "DownSampling":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
    },
    "UpSampling":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
    },
    "DualFilter":{
        "lr": "learning rate",
        "weight_decay": "weight decay",
        "mask_threshold": "mask threshold",
        "mask_type": "mask type",
        "ablat_rate": "ablation rate",
        "steps_warm_up": "warm up steps",
        "mask_emb": "embedding mask",
        "mask_clf": "classifier mask",
        "first_stage_step_frac": "first stage fraction"
    }
}

IGNORE_LIST = [
    "batch_size", 
    "model_id", 
    "nonlinear_classifier", 
    "steps",
    # unused by CAD
    "is_normalized", 
    "is_project", 
    "is_flipped"
]


DATASETS_TO_TEXT = {
    "Amazon_Reviews_2018": "AmazonReviews",
    "MIMIC_III_SubpopBench": "MIMICIII_SubpopBench",
    "MIMIC_III_Location": "MIMICIII_Location"
}


def to_longtable_latex(df, rows_per_table=45):
    def format_value(v):
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return str(v).replace('_', r'\_')
        if v == 0:
            return "0"
        
        if isinstance(v, int):
            return str(v)
        
        if abs(v) <= 0.01 or abs(v) >= 100:
            return f"{v:.1e}"
        
        # Standard formatting for mid-range floats
        if isinstance(v, float):
            return f"{v:.1f}"
        return str(v)
    df = df.copy()
    rows = []
    for _, row in df.iterrows():
        for p, v in row['hparams'].items():
            if p in IGNORE_LIST:
                continue

            rows.append({
                'Algorithm': row['algorithm'],
                'Parameter': HPARAMS_TO_TEXT[row['algorithm']][p] if p in HPARAMS_TO_TEXT[row['algorithm']].keys() else p,
                'Dataset': DATASETS_TO_TEXT[row['dataset']] if row['dataset'] in DATASETS_TO_TEXT.keys() else row['dataset'],
                'Value': format_value(v)
            })
    
    pivot_df = pd.DataFrame(rows).pivot(index=['Algorithm', 'Parameter'], columns='Dataset', values='Value')
    num_ds = len(pivot_df.columns)
    ds_names = " & ".join([f"\\textbf{{{c}}}" for c in pivot_df.columns])
    
    latex_rows = []
    algorithms = pivot_df.index.get_level_values('Algorithm').unique()
    
    for algo in algorithms:
        algo_params = pivot_df.loc[algo]
        n_params = len(algo_params)
        for i, (param, values) in enumerate(algo_params.iterrows()):
            val_str = " & ".join([str(v) for v in values])
            prefix = f"\\textbf{{{algo}}}" if i == 0 else ""
            latex_rows.append(f"{prefix} & {param} & {val_str} \\\\")
        latex_rows.append("\\midrule")

        chunks = [latex_rows[i:i + rows_per_table] for i in range(0, len(latex_rows), rows_per_table)]
        latex_tables = []

        for idx, chunk in enumerate(chunks):
            if chunk[-1] == "\\midrule":
                chunk = chunk[:-1]
            if len(chunk) > 0 and chunk[0] == "\\midrule":
                chunk = chunk[1:]
            suffix = " (Continued)" if idx > 0 else ""
            table_str = f"""
\\begin{{table*}}[ht]
\\centering
  \\small
  \\caption{{Hyperparameters and Optimal Values{suffix}}}
  \\begin{{tabular}}{{ll{'c' * num_ds}}}
    \\toprule
    \\textbf{{Algorithm}} & \\textbf{{Parameter}} & \\multicolumn{{{num_ds}}}{{c}}{{\\textbf{{Optimal Value}}}} \\\\
    \\cmidrule(lr){{3-{num_ds+2}}}
    & & {ds_names} \\\\
    \\midrule
    {" ".join(chunk)}
    \\bottomrule
  \\end{{tabular}}
\\end{{table*}}
"""
            latex_tables.append(table_str)
    
    return "\n".join(latex_tables)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default="train_output")
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--criteria', type=str, default='val_acc_worst')
    parser.add_argument('--rows_per_table', type=int, default=55)
    args = parser.parse_args()

    results = load_records(args.output_dir, depth=args.depth)
    table = load_hparam_table(results)
    idx = table.groupby(['dataset', 'algorithm'])[args.criteria].idxmax()
    optimal_hparam = table.loc[idx][['dataset', 'algorithm', 'hparams']]
    
    hparam_dict = {}
    for _, row in optimal_hparam.iterrows():
        ds = row['dataset']
        algo = row['algorithm']
        params = row['hparams']
        if ds not in hparam_dict:
            hparam_dict[ds] = {}
        hparam_dict[ds][algo] = params
    with open(os.path.join(args.output_dir, 'optimal_hparams.json'), 'w') as f:
        json.dump(hparam_dict, f, indent=4)

    print(to_longtable_latex(optimal_hparam, rows_per_table=args.rows_per_table))
