import pandas as pd
import numpy as np

from tqdm import tqdm

from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from typing import Optional, Literal
from scipy.sparse import hstack, issparse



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
        # check each column has at least one non-zero value
        confounders_train = (
            pd.get_dummies(
                pd.Categorical(
                    train_df[self.domain_col], 
                    categories=train_df[self.domain_col].unique()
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
    
        x_embeddings_confound_train = np.concatenate(
                [x_transform_train, confounders_train.values], axis=1
            )
        
        # fit the training data, add confounding dummy variables as predictors
        
        if backdoor:
            self.model.fit(X=x_embeddings_confound_train, y=y_train)
            self.p_z = []

            for i in train_df[self.domain_col].unique():
                self.p_z.append(
                    sum(train_df[self.domain_col] == i) / len(train_df)
            )
        else:
            self.model.fit(X=x_transform_train, y=y_train)
            
    def _fit(self, text: pd.Series):
        if self.transform == "Sentence-BERT":
            return self.vectorizer.encode(text)
        elif self.transform == "binaryUnigram":
            return self.vectorizer.fit_transform(text).toarray()
    
    def _transform(self, text: pd.Series):
        if self.transform == "Sentence-BERT":
            text = text.tolist()  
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
            return self.model.predict_proba(X=x_transform_test_df)

    def predict_proba(self, test_df: pd.DataFrame):
        return self._get_probs(test_df)[:,1]
    
    def predict(
        self, test_df: pd.DataFrame):
        return np.argmax(self._get_probs(test_df), axis=1)

   