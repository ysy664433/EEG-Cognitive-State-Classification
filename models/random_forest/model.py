from sklearn.ensemble import RandomForestClassifier


def build(params, seed):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                  max_depth=params["depth"], class_weight="balanced",
                                  n_jobs=4, random_state=seed)
