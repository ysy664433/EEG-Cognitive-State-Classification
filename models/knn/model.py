from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(params, seed):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(
        n_neighbors=params["k"], weights="distance", n_jobs=4))
