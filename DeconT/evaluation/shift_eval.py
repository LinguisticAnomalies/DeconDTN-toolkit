import sklearn.metrics as metrics
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LinearRegression
import torch
from collections import defaultdict
import logging
from typing import Union, List, Dict, Optional
import pandas as pd
import numpy as np
import statsmodels.api as sm    
import matplotlib.pyplot as plt
from DeconT.preprocessing.utils import get_alpha_binary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


class ShiftEval:
    def __init__(self,
                  model: torch.nn.Module,
                  label_col: str,
                  confounder_col: str=None,
                  alpha_train: Optional[float] = None,):
        self.model = model
        self.label_col = label_col
        self.confounder_col = confounder_col
        self.passed_instances = defaultdict(torch.Tensor)
        self.alpha_train = alpha_train

    
    def _register_instance(self, index, output):
        for i, idx in enumerate(index):
            self.passed_instances[idx] = output[i]
    

    def eval(self, test_set: Union[pd.DataFrame, Dict[str, pd.DataFrame]], test_ids: Optional[List[np.array]] = None, output_figs: bool = False):
        if isinstance(test_set, pd.DataFrame) and not test_ids:
            self.mode = 'point'
            logger.info(f"input test_set is a single dataframe, using point estimation")
        if isinstance(test_set, pd.DataFrame) and test_ids:
            self.mode = 'refactor'
            logger.info(f"input a single dataframe and a set of test ids, using point estimation")
        elif isinstance(test_set, Dict):
            self.mode = 'full'
            logger.info(f"input test_set is a dictionary of dataframes, using full estimation")
        else:
            raise ValueError(f"input test_set must be a single dataframe or a dictionary of dataframes")
        
        if self.mode == 'full':
            results = self._eval_full(self.model, test_set, output_figs)
        elif self.mode == 'point':
            results = self._eval_point(self.model, test_set)
        elif self.mode == 'refactor':
            results = self._eval_refactor(self.model, test_set, test_ids, output_figs)
        return results

    def _eval_refactor(self, model, test_df, test_ids, output_figs: bool = False):
        test_df = test_df.set_index(['test_id']).copy()
        # Single forward
        output = model.predict_proba(test_df)
        test_df['prob'] = output
        all_results = {}
        for test_id in test_ids:
            y_true = test_df.loc[test_id, self.label_col]
            y_prob = test_df.loc[test_id, 'prob']
            metrics = calculate_metrics(y_true, y_prob, test_df.loc[test_id, self.confounder_col])
            alpha = get_alpha_binary(test_df.loc[test_id], self.confounder_col, self.label_col)
            all_results[alpha] = metrics
        
        # calculate the slope of the log-log plot of alpha_test and auprc
        auprc_list = np.array([all_results[alpha_test]['auprc'] for alpha_test in all_results])
        alpha_test_list = np.array([float(alpha_test.split('=')[1]) for alpha_test in all_results])
        coef, _ = get_coefLog10(alpha_test_list, auprc_list)
        all_results['coef'] = coef
        
        if output_figs:
            self.make_figures(auprc_list, alpha_test_list, coef)
        return all_results

    def _eval_full(self, model, test_df, output_figs: bool = False):
        if not isinstance(test_df, Dict):
            logger.error("test_df must be a dictionary of dataframes, using point estimation instead")
            return
        all_results = {}
        for alpha_test in test_df:
            result = self._eval_point(model, test_df[alpha_test])
            all_results[alpha_test] = result
        
        # calculate the slope of the log-log plot of alpha_test and auprc
        auprc_list = np.array([all_results[alpha_test]['auprc'] for alpha_test in all_results])
        alpha_test_list = np.array([float(alpha_test.split('=')[1]) for alpha_test in all_results])
        coef, _ = get_coefLog10(alpha_test_list, auprc_list)
        all_results['coef'] = coef
        
        if output_figs:
            self.make_figures(auprc_list, alpha_test_list, coef)

        return all_results


    def _eval_point(self, model, test_df):  
        # get index of test_df
        curr_df = test_df.copy()
        remaining_test_df = curr_df[~curr_df.index.isin(self.passed_instances.keys())]

        if not remaining_test_df.empty:
            # drop duplicates by index
            remaining_test_df_set = remaining_test_df.loc[~remaining_test_df.index.duplicated(keep='first')]
            remaining_index_set = remaining_test_df_set.index
            # for transformer models
            remaining_test_df_set.reset_index(drop=True, inplace=True)
            # predict the remaining instances
            output = model.predict_proba(remaining_test_df_set)
            self._register_instance(remaining_index_set, output)
        # extract key and prob from the dictionary and merge it with test_df

        prob_map = {idx: prob.item() for idx, prob in self.passed_instances.items() if idx in test_df.index}
        curr_df['prob'] = curr_df.index.map(prob_map)
        y_true = curr_df[self.label_col]
        y_prob = curr_df['prob']
        metrics = calculate_metrics(y_true, y_prob, curr_df[self.confounder_col])

        return metrics
    

    def make_figures(self, auprc_list, alpha_test_list, coef):
        # make a line figure with alpha_test on x-axis and auprc on y-axis add a legend of the slope of the log-log plot of alpha_test and auprc
        plt.figure(figsize=(10, 5))
        log_alpha_test = np.log10(alpha_test_list)

        plt.plot(log_alpha_test, auprc_list, marker='o', linestyle='-', label=f"Slope: {coef:.2f}")
        if self.alpha_train is not None:
            plt.axvline(x=np.log10(self.alpha_train), color='red', linestyle='--', label=f'Alpha Train: {self.alpha_train}')
        # log 10 scale for x-axis
        # plt.xscale('log')
        plt.xlabel(r'$\log \alpha_{test}$', fontsize=14)
        plt.ylabel('AUPRC', fontsize=14)
        plt.title(r'AUPRC vs $\alpha_{test}$', fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig('shift_eval.png', dpi=200)


def get_calibrated_slope(y_true, y_prob, n_bins=10):

    _prob_true, _prob_pred = calibration_curve(
        y_true=y_true, y_prob=y_prob, n_bins=n_bins
    )
    _fc = LinearRegression(fit_intercept=False)
    calibration_val = _fc.fit(X=_prob_pred.reshape(-1, 1), y=_prob_true).coef_[0]

    return calibration_val


def calculate_metrics(y_true, y_prob, group, f1_cutoff=0.5):

    y_label = (y_prob > f1_cutoff).astype(int)
    auprc = metrics.average_precision_score(y_true=y_true, y_score=y_prob)
    auroc = metrics.roc_auc_score(y_true=y_true, y_score=y_prob)
    accuracy = metrics.accuracy_score(y_true=y_true, y_pred=y_label)

    t_vanilla = metrics.precision_recall_fscore_support(
        y_true=y_true,
        y_pred=y_label,
        average="binary",
        pos_label=1,
    )

    precision = t_vanilla[0]
    recall = t_vanilla[1]
    f1 = t_vanilla[2]

    calibration_slope = get_calibrated_slope(y_true=y_true, y_prob=y_prob, n_bins=10)

    # pos rate diff
    pos_group = y_prob[group == 1]
    neg_group = y_prob[group == 0]
    pos_rate = pos_group.mean()
    neg_rate = neg_group.mean()
    pos_rate_diff = np.abs(pos_rate - neg_rate)

    # fpr diff
    fpr_pos = metrics.recall_score(y_true[group == 1], y_label[group == 1])
    fpr_neg = metrics.recall_score(y_true[group == 0], y_label[group == 0])
    fpr_diff = np.abs(fpr_pos - fpr_neg)

    
    ret = {
        "accuracy": accuracy,
        "auprc": auprc,
        "auroc": auroc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "slope": calibration_slope,
        "pos_rate_diff": pos_rate_diff,
        "fpr_diff": fpr_diff,
    }

    return ret

def get_coefLog10(x, y):
    x = np.log10(x)
    x = sm.add_constant(x)

    lr_fit = sm.OLS(y, x)
    results = lr_fit.fit()

    return results.params[-1], results
