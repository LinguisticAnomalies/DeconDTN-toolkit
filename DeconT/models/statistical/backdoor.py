import pandas as pd
import numpy as np

from tqdm import tqdm

from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from typing import Optional, Literal
from scipy.sparse import hstack, issparse


#### Important for function calling
# model = RegressionModel()
# z_category = ["dynGen", "wsf"]
# y_Categories = [0, 1]
# domain_col = "dfSource"
# train_df = dfs['train']
# v = 10


# def inference(
#     df_in,
#     domain_col,
#     x_transform,
#     clf_backdoor,
#     clf_noBackdoor,
#     p_z,
#     z_category,
#     v,
#     n_yCats,
# ):
#     n_test_actual = len(df_in)
#     n_zCats = len(z_category)

#     # for testing set: construct pseudo-confounders, and then add them as dummy variables into embeddings
#     x_embeddings_confound_test_ls = []

#     for i in range(n_zCats):
#         a = np.empty((n_test_actual, n_zCats))
#         a.fill(0)
#         a[:, i] = v
#         _ = np.concatenate([x_transform, a], axis=1)
#         x_embeddings_confound_test_ls.append(_)

#     # prediction on testing data: use pseudo-confounders, store predictions for all scenarios of Z
#     y_probs_ls = []

#     for i in range(n_zCats):
#         _y_probs = clf_backdoor.predict_proba(X=x_embeddings_confound_test_ls[i])
#         y_probs_ls.append(_y_probs)

#     # calculate P(Y|X): sum(P(y|x,z) * P(z))
#     y_probs_confound = np.empty((n_test_actual, n_yCats))
#     y_probs_confound.fill(0)

#     for i in range(n_zCats):
#         y_probs_confound += y_probs_ls[i] * p_z[i]

#     y_probs_vanilla = clf_noBackdoor.predict_proba(X=x_transform)

#     return {
#         "probs_backdoor": y_probs_confound,
#         "probs_noBackdoor": y_probs_vanilla,
#     }


class BackDoorAdjust:

    def __init__(
        self,
        label: str,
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

        # self.train_df = train_df
        self.label = label
        self.domain_col = domain_col
        self.txt_col = txt_col
    
        self.v = v
        self.C = C
        self.penalty = penalty
        self.solver = solver
        self.transform = transform
        if transform == "Sentence-BERT":
            self.vectorizer = SentenceTransformer("all-MiniLM-L6-v2")
        elif transform == "binaryUnigram":
            self.vectorizer = CountVectorizer(
                binary=True, min_df=1, stop_words="english"
            )


    def train_and_debias(self, train_df: pd.DataFrame, backdoor: bool = True):
        
        self.n_ycats = train_df[self.label].nunique()
        self.n_zcats = train_df[self.domain_col].nunique()

        x_transform_train = self._fit(train_df[self.txt_col])
        y_train = train_df[self.label]

        confounders_train = (
            pd.get_dummies(
                pd.Categorical(
                    train_df[self.domain_col], categories=train_df[self.domain_col].unique()
                ),
                prefix="confounder",
            )
            * self.v
        )
        #####################  Confound: Backdoor Adjustment
        self.model = LogisticRegression(
            penalty=self.penalty,
            C=self.C,
            max_iter=1000,
            class_weight=None,
            solver=self.solver,
        )

        # for training set: add confounder as dummy variables
        if issparse(x_transform_train):
            x_embeddings_confound_train = hstack([x_transform_train, confounders_train.values])
        else:
            x_embeddings_confound_train = np.concatenate(
                [x_transform_train, confounders_train.values], axis=1
            )

        # fit the training data, add confounding dummy variables as predictors
        self.model.fit(X=x_embeddings_confound_train, y=y_train)
        
        if backdoor:
            self.p_z = []

            for i in train_df[self.domain_col].unique():
                self.p_z.append(
                    sum(train_df[self.domain_col] == i) / len(train_df)
            )
    def _fit(self, text: pd.Series):
        if self.transform == "Sentence-BERT":
            return self.vectorizer.encode(text)
        elif self.transform == "binaryUnigram":
            return self.vectorizer.fit_transform(text).toarray()
    
    def _transform(self, text: pd.Series):
        if self.transform == "Sentence-BERT":
            return self.vectorizer.encode(text)
        elif self.transform == "binaryUnigram":
            return self.vectorizer.transform(text).toarray()
        
    def _get_probs(self, test_df: pd.DataFrame):
        x_transform_test_df = self._transform(test_df[self.txt_col])
        if hasattr(self, "p_z"):
            y_probs_confound = np.empty((len(test_df), self.n_ycats))
            y_probs_confound.fill(0)
            for i in range(self.n_zcats):
                a = np.empty((len(test_df), self.n_zcats))
                a.fill(0)
                a[:, i] = self.v
                
                if issparse(x_transform_test_df):
                    joint_X = hstack([x_transform_test_df, a])
                else:
                    joint_X = np.concatenate([x_transform_test_df, a], axis=1)

                _y_probs = self.model.predict_proba(X=joint_X)
                y_probs_confound += _y_probs * self.p_z[i]

            return y_probs_confound
        
        else:
            return self.model.predict_proba(X=x_transform_test_df)[:,1]

    def predict_proba(self, test_df: pd.DataFrame):
        return self._get_probs(test_df)[:,1]
    
    def predict(
        self, test_df: pd.DataFrame):
        return np.argmax(self._get_probs(test_df), axis=1)

   