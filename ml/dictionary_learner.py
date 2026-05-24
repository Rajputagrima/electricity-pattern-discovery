import numpy as np
from sklearn.decomposition import MiniBatchDictionaryLearning

def learn_dictionary(subsequences, dict_size=15, alpha=0.1, max_iter=100):
    if not subsequences:
        return None, None, 0
    max_len = max(len(seg) for seg in subsequences)
    X = np.zeros((len(subsequences), max_len))
    for i, seg in enumerate(subsequences):
        X[i, :len(seg)] = seg
        if np.std(X[i]) > 1e-6:
            X[i] = (X[i] - np.mean(X[i])) / np.std(X[i])
    dlearn = MiniBatchDictionaryLearning(n_components=dict_size, alpha=alpha, batch_size=256, random_state=42, max_iter=max_iter)
    dict_learner = dlearn.fit(X)
    dictionary = dict_learner.components_
    return dictionary, dict_learner, max_len

def encode_subsequences(subsequences, dict_learner, max_len):
    X = np.zeros((len(subsequences), max_len))
    for i, seg in enumerate(subsequences):
        X[i, :len(seg)] = seg
        if np.std(X[i]) > 1e-6:
            X[i] = (X[i] - np.mean(X[i])) / np.std(X[i])
    return dict_learner.transform(X)