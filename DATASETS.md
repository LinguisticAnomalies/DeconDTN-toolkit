# Datasets
## Processing Datasets in This Toolkit

### CivilComments-wilds

Download from https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/data.

```bash
mkdir civilcomments && cd civilcomments
# Download the dataset to your path
kaggle competitions download -c jigsaw-unintended-bias-in-toxicity-classification
unzip jigsaw-unintended-bias-in-toxicity-classification.zip
```

### MIMIC-Note-subpopbench

1. [Obtain access](https://mimic.mit.edu/docs/gettingstarted/) to the [MIMIC-III Database](https://physionet.org/content/mimiciii/) on PhysioNet. 

2. Download from [physionet](https://physionet.org/content/mimiciii/1.4/).

3. Unzip the files.

```bash
mkdir subpopbench_mimic_note && cd subpopbench_mimic_note
# Download from Physionet
wget -r -N -c -np --user YOUR_USER_NAME --ask-password https://physionet.org/files/mimiciii/1.4/ADMISSIONS.csv.gz
wget -r -N -c -np --user YOUR_USER_NAME --ask-password https://physionet.org/files/mimiciii/1.4/ICUSTAYS.csv.gz
wget -r -N -c -np --user YOUR_USER_NAME --ask-password https://physionet.org/files/mimiciii/1.4/NOTEEVENTS.csv.gz
wget -r -N -c -np --user YOUR_USER_NAME --ask-password https://physionet.org/files/mimiciii/1.4/PATIENTS.csv.gz

# Unzip
gunzip -c ./physionet.org/files/mimiciii/1.4/ADMISSIONS.csv.gz > ADMISSIONS.csv
gunzip -c ./physionet.org/files/mimiciii/1.4/ICUSTAYS.csv.gz > ICUSTAYS.csv
gunzip -c ./physionet.org/files/mimiciii/1.4/NOTEEVENTS.csv.gz > NOTEEVENTS.csv
gunzip -c ./physionet.org/files/mimiciii/1.4/PATIENTS.csv.gz > PATIENTS.csv
```

### Amazon_Reviews_2018

1. Download the reviews from [link](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Clothing_Shoes_and_Jewelry.json.gz)
and the meta data from [link](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Clothing_Shoes_and_Jewelry.json.gz).

2. Unzip the `gz` files.

```bash
mkdir amazon_reviews_2018 && cd amazon_reviews_2018
# Download
wget https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Clothing_Shoes_and_Jewelry.json.gz
wget https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Clothing_Shoes_and_Jewelry.json.gz
# Unzip
gunzip Clothing_Shoes_and_Jewelry.json.gz
gunzip meta_Clothing_Shoes_and_Jewelry.json.gz
```

### SHAC

Fill the [Access Form](https://docs.google.com/forms/d/e/1FAIpQLSfwjnr_yqBTQhmGvpJqNdd01XwdnPEnCuaOGHCNaTH-2kmnvQ/viewform).

### HateSpeech

Download from [Dygen](https://raw.githubusercontent.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset/refs/heads/main/Dynamically%20Generated%20Hate%20Dataset%20v0.2.3.csv) and [WSF](https://github.com/Vicomtech/hate-speech-dataset).

```bash
mkdir hatespeech && cd hatespeech
## DynGen
wget https://raw.githubusercontent.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset/refs/heads/main/Dynamically%20Generated%20Hate%20Dataset%20v0.2.3.csv
## WSF
git clone https://github.com/Vicomtech/hate-speech-dataset.git
```


