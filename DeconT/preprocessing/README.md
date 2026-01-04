## CivilComments-wilds processing

#### Instructions

1. Download `all_data.csv` from https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/data.


2. Run `python process_labeled.py --root ROOT`, where `ROOT` is where you downloaded `ROOT`. This will create `all_data_with_identities.csv` in the same folder, which is the labeled data used in WILDS.

## MIMIC-Note-subpopbench processing

#### Instructions

1. [Obtain access](https://mimic.mit.edu/docs/gettingstarted/) to the [MIMIC-III Database](https://physionet.org/content/mimiciii/) on PhysioNet. 

2. Download from [physionet](https://physionet.org/content/mimiciii/1.4/).

3. Unzip the files.

4. Run `python preprocess_subpopbench_mimic_note.py --root ROOT`, , where `ROOT` is where you downloaded `ROOT`. This will create `subpopbench_mimicnote.csv` in the same folder, which is the labeled data used in SubpopBench.

## Amazon_Reviews_2018 processing

#### Instructions

1. Download the reviews from [link](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Clothing_Shoes_and_Jewelry.json.gz)
and the meta data from [link](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Clothing_Shoes_and_Jewelry.json.gz).

2. Unzip the `gz` files.

## SHAC processing

#### Instructions

1. Fill the [Access Form](https://docs.google.com/forms/d/e/1FAIpQLSfwjnr_yqBTQhmGvpJqNdd01XwdnPEnCuaOGHCNaTH-2kmnvQ/viewform).

## HateSpeech processing

#### Instructions