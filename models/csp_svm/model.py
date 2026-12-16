from mne.decoding import CSP
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build(params, seed):
    return make_pipeline(CSP(n_components=params["components"], reg=0.1,
                             log=True, norm_trace=False),
                         StandardScaler(), SVC(C=params["C"], class_weight="balanced"))
