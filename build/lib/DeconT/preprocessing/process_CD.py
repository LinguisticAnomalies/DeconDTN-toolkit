import sys
import numpy as np
import pandas as pd


def merge_text(texts, n_previous_context=3):
    ret = []

    for idx, text in enumerate(texts):
        # No separator
        # _text = " ".join(texts[:(idx + 1)][(-1 * n_previous_context):])

        # ret.append(_text)

        # add <SEP> before last sentence
        _texts = texts[: (idx + 1)][(-1 * n_previous_context):].tolist()
        _text = " ".join(_texts[:-1]) + "<SEP>" + _texts[-1]

        ret.append(_text)
    return ret


def load_avh(
    distortions,
    data_path: str,
    use_context=False,
    combineLabel=True,
    n_context_previous=3,
):
    """
    data_path: "analyses/step400_avh_10_Category_4_Bucket_data/client_corpus/corpus.csv"
    """
    df_avh = pd.read_csv(data_path)

    df_avh.rename(columns={"AD_10": "AD"}, inplace=True)

    if use_context:
        df_avh_context = df_avh.copy()

        df_avh_context["sent_id_int"] = df_avh_context["sent_id"].str[1:].astype(
            int)

        df_avh_context = df_avh_context.sort_values(
            ["avh_id", "sent_id_int"], ascending=True
        )

        df_avh_context["text"] = df_avh_context.groupby("avh_id")["text"].transform(
            lambda x: merge_text(x, n_previous_context=n_context_previous)
        )

        if combineLabel:
            df_avh_context[distortions] = (
                df_avh_context[distortions]
                .rolling(n_context_previous, min_periods=1)
                .sum()
                .fillna(0)
                .clip(upper=1)
            )

        df_avh = df_avh_context.copy()

    return df_avh


def load_r56(
    distortions,
    data_path: str,
):
    """
    data_path: "analyses/step500_r56_10_Category_data/client_corpus/corpus.csv"
    """

    df_r56 = pd.read_csv(data_path)
    # this "AD" column was provided in the original raw data...
    # It does not mean "any of 10 distortions", but instead means "any distortion" in general, so it's not good for transfer learning
    df_r56.drop("AD", axis=1, inplace=True)

    df_r56.rename(columns={"AD_10": "AD"}, inplace=True)

    return df_r56


def load_cd(data_path_avh, data_path_r56):

    df_avh = load_avh(
        distortions=None,
        data_path=data_path_avh,
        use_context=False,
        combineLabel=False,
        n_context_previous=None,
    )

    df_r56 = load_r56(data_path=data_path_r56, distortions=None)

    df_r56.rename(columns={"Text": "text"}, inplace=True)
    df_r56 = df_r56[~df_r56["text"].isna()].reset_index(drop=True)

    df_avh = df_avh[~df_avh["text"].isna()].reset_index(drop=True)

    df_avh["label_binary"] = df_avh["AD"].astype(int)
    df_avh["label"] = df_avh["AD"].astype(int)
    df_avh["dfSource"] = "avh"

    df_r56["label_binary"] = df_r56["AD"].astype(int)
    df_r56["label"] = df_r56["AD"].astype(int)
    df_r56["dfSource"] = "r56"

    return {"avh": df_avh, "r56": df_r56}
