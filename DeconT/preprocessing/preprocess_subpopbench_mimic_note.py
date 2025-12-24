import pandas as pd
import numpy as np
import argparse

def bin_age(age):
    bins = [
        (18, 30),
        (30, 45),
        (45, 55),
        (55, 65),
        (65, 75),
        (75, 90),
    ]

    for c, i in enumerate(bins):
        if (i[0] <= age < i[1]) or (c == len(bins) - 1 and age == i[1]):
            return f'{i[0]}-{i[1]}'

def main(args):
    root = args.root
    adm = pd.read_csv(root + 'ADMISSIONS.csv')
    pat = pd.read_csv(root + 'PATIENTS.csv')
    ie = pd.read_csv(root + 'ICUSTAYS.csv')
    ne = pd.read_csv(root + 'NOTEEVENTS.csv')

    adm.columns = [c.lower() for c in adm.columns]
    pat.columns = [c.lower() for c in pat.columns]
    ne.columns = [c.lower() for c in ne.columns]
    ie.columns = [c.lower() for c in ie.columns]

    # Demographics
    # 1. Joins (Inner Joins)
    # Joining icustays (ie), admissions (adm), and patients (pat)
    df = ie.merge(adm, on='hadm_id', suffixes=('', '_adm')) \
        .merge(pat, on='subject_id', suffixes=('', '_pat'))
    df.columns = [c.lower() for c in df.columns]
    # 2. Filtering
    # WHERE adm.has_chartevents_data = 1
    df = df[df['has_chartevents_data'] == 1].copy()
    # 3. Ensure datetime types for calculations
    date_cols = ['admittime', 'dischtime', 'dob', 'intime', 'outtime', 'deathtime']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col])
    # 4. Length of Stay and Age Calculations
    # (Rounding to 4 decimal places as per SQL)
    df['los_hospital'] = (df['dischtime'].dt.date - df['admittime'].dt.date).apply(lambda x: x.days).astype(float)
    df['age'] = ((df['admittime'].dt.date - df['dob'].dt.date).apply(lambda x: x.days) / 365.0).round(4)
    df['los_icu'] = (df['outtime'] - df['intime']).dt.total_seconds() / 86400
    # 5. Mortality Flags (CASE WHEN statements)
    df['mort_hosp'] = ((df['deathtime'] >= df['admittime']) & (df['deathtime'] <= df['dischtime'])).astype(int)
    df['mort_icu'] = ((df['deathtime'] >= df['intime']) & (df['deathtime'] <= df['outtime'])).astype(int)
    df['mort_oneyr'] = ((df['deathtime'] >= df['admittime']) & 
                        (df['deathtime'] <= df['admittime'] + pd.Timedelta(days=365))).astype(int)
    # 6. Window Functions (DENSE_RANK)
    # hospstay_seq: Rank admissions per subject by admittime
    df['hospstay_seq'] = df.groupby('subject_id')['admittime'].rank(method='dense').astype(int)
    df['first_hosp_stay'] = (df['hospstay_seq'] == 1).astype(int)

    # icustay_seq: Rank ICU stays per admission by intime
    df['icustay_seq'] = df.groupby('hadm_id')['intime'].rank(method='dense').astype(int)
    df['first_icu_stay'] = (df['icustay_seq'] == 1).astype(int)
    # 7. Final Selection and Ordering
    cols_to_keep = [
        'subject_id', 'hadm_id', 'icustay_id', 'gender', 'admittime', 'dischtime', 
        'diagnosis', 'los_hospital', 'age', 'ethnicity', 'admission_type', 
        'insurance', 'mort_hosp', 'mort_icu', 'mort_oneyr', 'hospstay_seq', 
        'first_hosp_stay', 'intime', 'outtime', 'first_careunit', 'los_icu', 
        'icustay_seq', 'first_icu_stay'
    ]

    den = df[cols_to_keep].sort_values(['subject_id', 'admittime', 'intime'])
    # ---- drop patients with less than 48 hour
    den['los_icu_hr'] = (den.outtime - den.intime).dt.total_seconds() / 3600.0
    den = den[(den.los_icu_hr >= 48)]
    den = den[(den.age < 300)]
    den.drop('los_icu_hr', axis=1, inplace=True)

    # ---- clean up

    # micu --> medical 
    # csru --> cardiac surgery recovery unit 
    # sicu --> surgical icu 
    # tsicu --> Trauma Surgical Intensive Care Unit
    # NICU --> Neonatal 

    den['adult_icu'] = np.where(den['first_careunit'].isin(['PICU', 'NICU']), 0, 1)

    # no need to yell 
    den.ethnicity = den.ethnicity.str.lower()
    den.ethnicity.loc[(den.ethnicity.str.contains('^white'))] = 'white'
    den.ethnicity.loc[(den.ethnicity.str.contains('^black'))] = 'black'
    den.ethnicity.loc[~(den.ethnicity.str.contains('|'.join(['white', 'black'])))] = 'other'

    den.drop(['diagnosis', 'hospstay_seq', 'los_icu', 'icustay_seq', 'admittime', 'dischtime', 'los_hospital', 'intime',
            'outtime', 'first_careunit'], axis=1, inplace=True)

    den = den[(den['adult_icu'] == 1)].dropna()

    # Note
    # 1. Merge the two DataFrames (Left Join)
    df = pd.merge(ie, ne, on=['subject_id', 'hadm_id'], how='left')

    # 2. Apply the filtering conditions
    # Filter 1: Category is not 'Discharge summary'
    df = df[df['category'] != 'Discharge summary']

    # Filter 2: charttime is between intime and (intime + 48 hours)
    # Ensure columns are in datetime format first
    df['intime'] = pd.to_datetime(df['intime'])
    df['charttime'] = pd.to_datetime(df['charttime'])

    mask = (df['charttime'] >= df['intime']) & \
        (df['charttime'] <= df['intime'] + pd.Timedelta(hours=48))
    df = df[mask]

    # 3. Group by IDs and aggregate the text (string_agg)
    # We join the text snippets with a space
    df = df.groupby(['subject_id', 'hadm_id', 'icustay_id'])['text'] \
            .apply(lambda x: ' '.join(x.astype(str))) \
            .reset_index(name='chartext')

    # 4. Sort the final results
    notes48 = df.sort_values(['subject_id', 'hadm_id', 'icustay_id'])
    output_df = notes48.merge(den, on=['subject_id', 'hadm_id', 'icustay_id'], how='inner')
    output_df['age_group'] = output_df.age.apply(bin_age)
    output_df.to_csv(root + 'subpopbench_mimicnote.csv')


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--root", type=str, default='')
    args = argparser.parse_args()

    main(args)