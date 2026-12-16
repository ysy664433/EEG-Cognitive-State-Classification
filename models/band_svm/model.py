from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build(params, seed):
    return make_pipeline(StandardScaler(), SVC(C=params["C"], class_weight="balanced"))
