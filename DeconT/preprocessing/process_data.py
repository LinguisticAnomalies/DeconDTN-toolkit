import pandas as pd
import numpy as np
import pathlib
import itertools
import os
import sys
import glob
from typing import List, Dict, Union, Tuple


def load_data(data_name:str) -> Tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """
    Load the data from the data_name.
    """
    
    if data_name == 'pitts':
        pitts_path = pathlib.Path(__file__).parent.parent / "example_data" / "processed_pitts_last.csv"
        df_pitts = pd.read_csv(pitts_path)
        gender_map = {'female': 1, 'male': 0} # code female as 1
        df_pitts['gender'] = df_pitts['gender'].replace(gender_map)
        # split original dataset into two
        df_pitts_male = df_pitts.query("gender==0").reset_index(drop=True)
        df_pitts_female = df_pitts.query("gender==1").reset_index(drop=True)
        
        return (df_pitts_male, df_pitts_female), 'label', 'gender'

    elif data_name == 'shac':
        shac_path = pathlib.Path(__file__).parent.parent / "example_data" / "processed_SHAC.csv" 
        df_shac = pd.read_csv(shac_path)
        location_map = {'uw': 0, 'mimic': 1}
        df_shac['location'] = df_shac["location"].apply(lambda x: location_map[x])
        df_shac['label'] = df_shac['Drug'].astype(int)
        df_shac = df_shac[['text', 'label', 'location', 'id']]
        df_uw = df_shac.query("location==0").reset_index(drop=True)
        df_mimic = df_shac.query("location==1").reset_index(drop=True)
        
        return (df_uw, df_mimic), 'label', 'location'
    
    elif data_name == 'hate_speech':
        hate_speech_dir= pathlib.Path(__file__).parent.parent / "example_data" / "hate_speech"
        df_dynGen = load_HateSpeech_dynGen(
            file=hate_speech_dir / "hate_speech_dynGen.csv",
        )
        df_wsf = load_HateSpeech_wsf(
            file=hate_speech_dir /  "hate_speech_wsf.csv",
            annotation_file=hate_speech_dir / "hate_speech_wsf_annotations.csv",
        )
        return (df_dynGen, df_wsf), 'label', 'source'


# helper functions
# ------------------------------------------------------------------------------------------------
def load_HateSpeech_dynGen(
    file: str,
):
    """
    "Dynamically-Generated-Hate-Speech-Dataset/Dynamically Generated Hate Dataset v0.2.3.csv"

    Paper: Vidgen B, Thrush T, Waseem Z, Kiela D. ***Learning from the worst: Dynamically generated datasets to improve online hate detection.*** arXiv preprint arXiv:2012.15761. 2020 Dec 31.

    Source: https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset
    """

    df_dynGen = pd.read_csv(
        file,
    )

    df_dynGen["annot_label"] = df_dynGen["label"].map({"hate": "hate", "nothate": "nothate"})
    df_dynGen["source"] = "dynGen"
    df_dynGen["label"] = df_dynGen["label"].map({"hate": 1, "nothate": 0})

    df_dynGen["ssid"] = ["dynGen_" + str(x) for x in np.arange(len(df_dynGen))]

    return df_dynGen


def load_HateSpeech_wsf(
    file: str,
    annotation_file: str,
):
    """
    file: "hateSpeech_Bulla2023/hate-speech-dataset/all_files/"
    annotation_file: "hateSpeech_Bulla2023/hate-speech-dataset/annotations_metadata.csv"

    Paper: De Gibert O, Perez N, García-Pablos A, Cuadros M. ***Hate speech dataset from a white supremacy forum.*** arXiv preprint arXiv:1809.04444. 2018 Sep 12.

    Source: https://github.com/Vicomtech/hate-speech-dataset
    """
    # (2)  wsf
    ls_allFiles = pathlib.Path(file).glob("*.txt")

    ls_id = []
    ls_text = []

    for ifile in ls_allFiles:
        ls_id.append(ifile.name.split(".txt")[0])
        with open(ifile, "r") as f:
            ls_text.append(f.read())

    df_wsf_raw = pd.DataFrame({"file_id": ls_id, "text": ls_text})

    df_wsf_annotation = pd.read_csv(annotation_file)

    df_wsf = df_wsf_raw.merge(df_wsf_annotation, on="file_id", how="inner")

    df_wsf = df_wsf[df_wsf["label"].isin(["hate", "noHate"])].reset_index(drop=True)

    df_wsf["annot_label"] = df_wsf["label"]
    df_wsf["source"] = "wsf"
    df_wsf["label"] = df_wsf["label"].map({"hate": 1, "nothate": 0})

    df_wsf["ssid"] = ["wsf_" + str(x) for x in np.arange(len(df_wsf))]

    return df_wsf


def load_HateSpeech_youtube(
    file: str,
):
    """
    "hateSpeech_Bulla2023/HS_YouTube/IMSyPP_EN_YouTube_comments_evaluation_context.csv",

    Source: https://www.clarin.si/repository/xmlui/handle/11356/1454
    """
    df_yt = pd.read_csv(file)
    df_yt = df_yt.query("Type.isin(['0. appropriate', '2. offensive'])").reset_index(
        drop=True
    )

    df_yt["label"] = df_yt["Type"].map({"2. offensive": 1, "0. appropriate": 0})
    df_yt = df_yt.rename(columns={"Text": "text"})

    return df_yt

def getEventTriggerStatusCode(event_line):
    _ = event_line.split("\t")[1].split(" ")

    ret = {}
    ret["Event"] = _[0].split(":")[0]

    for s in _:
        if s.startswith("Status"):
            ret["StatusCode"] = s.split(":")[1]
            break
        else:
            ret["StatusCode"] = ""

    return ret


def translateStatusCode(attribute, statusCode):

    for a in attribute:
        if a.split(" ")[1] == statusCode:
            codeName = a.split(" ")[-1]
            break
        else:
            codeName = ""

    return codeName


def findEventAttribute(annotation_text):
    _T = []
    _E = []
    _A = []

    events = ["Drug", "Alcohol", "Tobacco"]

    ret = {}

    for _ in annotation_text:
        if _.startswith("T"):
            _T.append(_.split("\t")[0])
        elif _.startswith("E"):
            _E.append(_)
        elif _.startswith("A"):
            _A.append(_)

    for e in events:
        ret[e] = []

        for _event_line in _E:
            etsc = getEventTriggerStatusCode(event_line=_event_line)
            if etsc["Event"] == e:
                status = translateStatusCode(
                    attribute=_A, statusCode=etsc["StatusCode"]
                )
                if status != "":
                    ret[e].append(status)

    return ret


def runEventRetriever(base_dir, file_group):
    ret = {}

    annotation_files = glob.glob(os.path.join(base_dir, file_group, "*.ann"))

    for _file in annotation_files:
        file_id = os.path.basename(_file.split(".")[0])

        with open(_file) as f:
            tmp = f.read().splitlines()

        ret[file_id] = findEventAttribute(annotation_text=tmp)

    return ret


def getBinaryLabel(pt_event_attribute):
    ret = {}
    for k, v in pt_event_attribute.items():
        _ret_event = {}
        for ek, ev in v.items():
            attributes = set(ev)
            if len(attributes) == 0:
                binarylabel = np.nan
            elif ("current" in attributes) or ("past" in attributes):
                binarylabel = True
            else:
                binarylabel = False

            _ret_event[ek] = binarylabel

        ret[k] = _ret_event

    return ret


def getPatientLabel(base_dir, file_group):
    events = ["Drug", "Alcohol", "Tobacco"]
    pt_event_attribute = runEventRetriever(base_dir=base_dir, file_group=file_group)
    pt_event_BLabel = getBinaryLabel(pt_event_attribute=pt_event_attribute)

    df = pd.DataFrame(pt_event_BLabel).T.reset_index().rename(columns={"index": "id"})

    df["SubstanceAgg"] = df[events].sum(axis=1).astype(bool)

    return df

def merge_text(texts, n_previous_context=3):
    ret = []

    for idx, text in enumerate(texts):
        _texts = texts[: (idx + 1)][(-1 * n_previous_context) :].tolist()
        _text = " ".join(_texts[:-1]) + "<SEP>" + _texts[-1]

        ret.append(_text)
    return ret

def load_SHAC(
    base_dir: str,
):
    '''
    base_dir: "SocialDeterminants_SHAC_n2c2_2022/n2c2_sdoh_challenge"
    '''
    # label reader
    ls_labels = []

    tmp = {}
    for c in itertools.product(["train", "dev", "test"], ["uw", "mimic"]):
        file_group = c[0] + "/" + c[1]

        _ = getPatientLabel(base_dir=base_dir, file_group=file_group)
        _["set"] = c[0]
        _["location"] = c[1]
        ls_labels.append(_)

    df_labels = pd.concat(ls_labels).reset_index(drop=True)

    # txt reader
    txt_files = []
    for _ in glob.glob(os.path.join(base_dir, "*/*/*.txt")):
        txt_files.append(_)

    list_txt = []
    for _file in txt_files:
        with open(_file) as f:
            list_txt.append(f.read().replace("\n", " "))

    df_txt = pd.DataFrame(
        {"id": [os.path.basename(i).split(".")[0] for i in txt_files], "text": list_txt}
    )

    # merge annotation and text
    df_all = df_labels.merge(df_txt, on="id", how="inner")

    return df_all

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

        df_avh_context["sent_id_int"] = df_avh_context["sent_id"].str[1:].astype(int)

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