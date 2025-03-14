import pandas as pd
import numpy as np

from tqdm import tqdm

from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from typing import Optional, Literal




#### Important for function calling
# model = RegressionModel()
# z_category = ["dynGen", "wsf"]
# y_Categories = [0, 1]
# domain_col = "dfSource"
# train_df = dfs['train']
# v = 10


def doInference(
    df_in,
    domain_col,
    x_transform,
    clf_backdoor,
    clf_noBackdoor,
    p_z,
    z_category,
    v,
    n_yCats,
):
    confounders_test = (
        pd.get_dummies(
            pd.Categorical(df_in[domain_col], categories=z_category),
            prefix="confounder",
        )
        * v
    )

    n_test_actual = len(df_in)
    n_zCats = len(z_category)

    # for testing set: construct pseudo-confounders, and then add them as dummy variables into embeddings
    x_embeddings_confound_test_ls = []

    for i in range(n_zCats):
        a = np.empty((n_test_actual, n_zCats))
        a.fill(0)
        a[:, i] = v
        _ = np.concatenate([x_transform, a], axis=1)
        x_embeddings_confound_test_ls.append(_)

    # prediction on testing data: use pseudo-confounders, store predictions for all scenarios of Z
    y_probs_ls = []

    for i in range(n_zCats):
        _y_probs = clf_backdoor.predict_proba(X=x_embeddings_confound_test_ls[i])
        y_probs_ls.append(_y_probs)

    # calculate P(Y|X): sum(P(y|x,z) * P(z))
    y_probs_confound = np.empty((n_test_actual, n_yCats))
    y_probs_confound.fill(0)

    for i in range(n_zCats):
        y_probs_confound += y_probs_ls[i] * p_z[i]

    y_probs_vanilla = clf_noBackdoor.predict_proba(X=x_transform)

    return {
        "probs_backdoor": y_probs_confound,
        "probs_noBackdoor": y_probs_vanilla,
    }


class RegressionModel:

    def __init__(
        self,
        train_df: pd.DataFrame,
        label: str,
        z_category: list,
        y_Categories: list,
        domain_col: str,
        txt_col: str = "text",
        v: int = 10,
        transform: Literal["binaryUnigram", "Sentence-BERT"] = "binaryUnigram",
        penalty: Literal["l1", "l2", "elastic", None] = "l2",
        solver: Literal[
            "lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"
        ] = "lbfgs",
        C: int = 1,
    ):

        self.train_df = train_df
        self.label = label
        self.domain_col = domain_col
        self.txt_col = txt_col
        self.z_category = z_category
        self.y_Categories = y_Categories

        self.v = v
        self.C = C
        self.penalty = penalty
        self.solver = solver
        self.transform = transform

        self.n_yCats = len(self.y_Categories)
        self.n_zCats = len(self.z_category)

        if transform == "Sentence-BERT":
            self.vectorizer = SentenceTransformer("all-MiniLM-L6-v2")
        elif transform == "binaryUnigram":
            self.vectorizer = CountVectorizer(
                binary=True, min_df=1, stop_words="english"
            )

    def train(self, output_dir: str):

        if self.transform == "Sentence-BERT":
            # use Sentence-BERT to encode sentences
            x_transform_train = self.vectorizer.encode(self.train_df[self.txt_col])

        elif self.transform == "binaryUnigram":
            x_transform_train = self.vectorizer.fit_transform(
                self.train_df[self.txt_col]
            ).toarray()

        y_train = self.train_df[self.label]

        confounders_train = (
            pd.get_dummies(
                pd.Categorical(
                    self.train_df[self.domain_col], categories=self.z_category
                ),
                prefix="confounder",
            )
            * self.v
        )

        #####################  Confound: Backdoor Adjustment
        self.clf = LogisticRegression(
            penalty=self.penalty,
            C=self.C,
            max_iter=1000,
            class_weight=None,
            solver=self.solver,
        )

        # for training set: add confounder as dummy variables
        x_embeddings_confound_train = np.concatenate(
            [x_transform_train, confounders_train], axis=1
        )

        # fit the training data, add confounding dummy variables as predictors
        self.clf.fit(X=x_embeddings_confound_train, y=y_train)

        # calculate P(Z): NOTE: this may not be useful, because it is pre-defined!!!!
        self.p_z = []

        for i in self.z_category:
            self.p_z.append(
                sum(self.train_df[self.domain_col] == i) / len(self.train_df)
            )

        #####################  Simple Logistic Regression, WITHOUT confounder
        self.clf_vanilla = LogisticRegression(
            penalty=self.penalty,
            C=self.C,
            max_iter=1000,
            class_weight=None,
            solver=self.solver,
        )

        self.clf_vanilla.fit(X=x_transform_train, y=y_train)

    def predict(self, 
                test_df: pd.DataFrame,
                adjust_mode: Literal["noBackdoor", 'Backdoor']):

        if self.transform == "Sentence-BERT":
            x_transform_test_df = self.vectorizer.encode(test_df[self.txt_col])
        elif self.transform == "binaryUnigram":
            x_transform_test_df = self.vectorizer.transform(
                test_df[self.txt_col]
            ).toarray()

        inference_df = doInference(
            df_in=test_df,
            x_transform=x_transform_test_df,
            domain_col=self.domain_col,
            clf_backdoor=self.clf,
            clf_noBackdoor=self.clf_vanilla,
            p_z=self.p_z,
            z_category=self.z_category,
            v=self.v,
            n_yCats=self.n_yCats,
        )

        return inference_df
