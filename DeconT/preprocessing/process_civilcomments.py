# Adpat from the Wi https://github.com/p-lambda/wilds/tree/main/dataset_preprocessing/civilcomments

import pandas as pd
from matplotlib import pyplot as plt
import os,sys
import numpy as np
from tqdm import tqdm
import argparse

ORIG_ATTRS = [
        'male',
        'female',
        'transgender',
        'other_gender',
        'heterosexual',
        'homosexual_gay_or_lesbian',
        'bisexual',
        'other_sexual_orientation',
        'christian',
        'jewish',
        'muslim',
        'hindu',
        'buddhist',
        'atheist',
        'other_religion',
        'black',
        'white',
        'asian',
        'latino',
        'other_race_or_ethnicity',
        'physical_disability',
        'intellectual_or_learning_disability',
        'psychiatric_or_mental_illness',
        'other_disability',
    ]

AGGREGATE_ATTRS = {
    'LGBTQ': [
        'homosexual_gay_or_lesbian',
        'bisexual',
        'other_sexual_orientation',
        'transgender',
        'other_gender'],
    'other_religions': [
        'jewish',
        'hindu',
        'buddhist',
        'atheist',
        'other_religion'
    ],
    'asian_latino_etc': [
        'asian',
        'latino',
        'other_race_or_ethnicity'
    ],
    'disability_any': [
        'physical_disability',
        'intellectual_or_learning_disability',
        'psychiatric_or_mental_illness',
        'other_disability',
    ],
    'identity_any': ORIG_ATTRS,
}

GROUP_ATTRS = {
    'gender': [
        'male',
        'female',
        'transgender',
        'other_gender',
    ],
    'orientation': [
        'heterosexual',
        'homosexual_gay_or_lesbian',
        'bisexual',
        'other_sexual_orientation',
    ],
    'religion': [
        'christian',
        'jewish',
        'muslim',
        'hindu',
        'buddhist',
        'atheist',
        'other_religion'
    ],
    'race': [
        'black',
        'white',
        'asian',
        'latino',
        'other_race_or_ethnicity'
    ],
    'disability': [
        'physical_disability',
        'intellectual_or_learning_disability',
        'psychiatric_or_mental_illness',
        'other_disability',
    ]
}

def load_df(root):
    """
    Loads the data and removes all examples where we don't have identity annotations.
    """
    df = pd.read_csv(os.path.join(root, 'all_data.csv'))
    df = df.loc[(df['identity_annotator_count'] > 0), :]
    df = df.reset_index(drop=True)
    return df

def augment_df(df):
    """
    Augment the dataframe with auxiliary attributes.
    First, we create aggregate attributes, like `LGBTQ` or `other_religions`.
    These are aggregated because there would otherwise not be enough examples to accurately
    estimate their accuracy.

    Next, for each category of demographics (e.g., race, gender), we construct an auxiliary
    attribute (e.g., `na_race`, `na_gender`) that is 1 if the comment has no identities related to
    that demographic, and is 0 otherwise.
    Note that we can't just create a single multi-valued attribute like `gender` because there's
    substantial overlap: for example, 4.6% of comments mention both male and female identities.
    """
    df = df.copy()
    for aggregate_attr in AGGREGATE_ATTRS:
        aggregate_mask = pd.Series([False] * len(df))
        for attr in AGGREGATE_ATTRS[aggregate_attr]:
            attr_mask = (df[attr] >= 0.5)
            aggregate_mask = aggregate_mask | attr_mask
        df[aggregate_attr] = 0
        df.loc[aggregate_mask, aggregate_attr] = 1

    attr_count = np.zeros(len(df))
    for attr in ORIG_ATTRS:
        attr_mask = (df[attr] >= 0.5)
        attr_count += attr_mask
    df['num_identities'] = attr_count
    df['more_than_one_identity'] = (attr_count > 1)

    for group in GROUP_ATTRS:
        print(f'## {group}')
        counts = {}
        na_mask = np.ones(len(df))
        for attr in GROUP_ATTRS[group]:
            attr_mask = (df[attr] >= 0.5)
            na_mask = na_mask & ~attr_mask
            counts[attr] = np.mean(attr_mask)
        counts['n/a'] = np.mean(na_mask)

        col_name = f'na_{group}'
        df[col_name] = 0
        df.loc[na_mask, col_name] = 1

        for k, v in counts.items():
            print(f'{k:40s}: {v:.4f}')
        print()
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    args = parser.parse_args()

    df = load_df(args.root)
    df = augment_df(df)
    df.to_csv(os.path.join(args.root, f'all_data_with_identities.csv'))
