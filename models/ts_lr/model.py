from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(params, seed):
    return make_pipeline(Covariances(estimator="oas"),
                         TangentSpace(metric="riemann", tsupdate=False),
                         StandardScaler(), LogisticRegression(C=params["C"], max_iter=3000,
                                                               class_weight="balanced", random_state=seed))
