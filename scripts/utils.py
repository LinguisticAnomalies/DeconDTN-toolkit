import json
import os

import pandas as pd
import tqdm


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
            with open(file_path) as f:
                for line in f:
                    # Strip newline and load
                    records.append(json.loads(line.strip()))
        except (OSError, json.JSONDecodeError):
            continue

    return records


def load_hparam_table(results):
    print("loading records...")
    tables = []
    for _, result in tqdm.tqdm(enumerate(results), total=len(results)):
        result = {k: v for k, v in result.items() if "_b_" not in k}
        args = result.pop("args")
        result.update(**args)
        table = pd.DataFrame([result])
        tables.append(table)
    print("processing records...")
    tables = pd.concat(tables, ignore_index=True, join="inner", axis=0)
    tables = tables.reset_index(drop=True)
    # filter the 1st stage of the 2-stage algs
    table = table[
        ~table.apply(
            lambda row: (
                "first_stage_step_frac" in row["hparams"]
                and row["step"] < row["steps"] * row["hparams"]["first_stage_step_frac"]
            ),
            axis=1,
        )
    ]
    return tables
