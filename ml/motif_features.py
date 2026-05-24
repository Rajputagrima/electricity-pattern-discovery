import numpy as np
from ml.subsequence_extractor import get_all_subsequences
from ml.dictionary_learner import learn_dictionary

def compute_motif_features(daily_curves_dict, dictionary=None, dict_learner=None, max_len=None):
    all_seqs = get_all_subsequences(daily_curves_dict, min_len=4)
    if not all_seqs:
        return None, None, None
    if dictionary is None:
        dictionary, dict_learner, max_len = learn_dictionary(all_seqs)
    household_features = {}
    for household, data in daily_curves_dict.items():
        household_seqs = []
        for curve in data['curves']:
            if np.std(curve) > 1e-6:
                curve_norm = (curve - np.mean(curve)) / np.std(curve)
            else:
                curve_norm = curve
            from ml.change_point import detect_change_points_cusum, extract_variable_length_subsequences
            change_points = detect_change_points_cusum(curve_norm, threshold=0.8, min_distance=4)
            segs = extract_variable_length_subsequences(curve_norm, change_points, min_len=4)
            household_seqs.extend(segs)
        if not household_seqs:
            motif_freq = np.zeros(dict_learner.n_components)
            motif_entropy = 0
            recon_error = 0
        else:
            X_house = np.zeros((len(household_seqs), max_len))
            for i, seg in enumerate(household_seqs):
                X_house[i, :len(seg)] = seg
                if np.std(X_house[i]) > 1e-6:
                    X_house[i] = (X_house[i] - np.mean(X_house[i])) / np.std(X_house[i])
            codes = dict_learner.transform(X_house)
            motif_freq = (codes > 1e-6).sum(axis=0) / len(household_seqs)
            p = motif_freq / (motif_freq.sum() + 1e-9)
            motif_entropy = -np.sum(p * np.log(p + 1e-9))
            reconstructed = np.dot(codes, dictionary)
            recon_error = np.mean((X_house - reconstructed)**2)
        household_features[household] = {
            'motif_freq': motif_freq,
            'entropy': motif_entropy,
            'recon_error': recon_error,
            'num_days': len(data['curves'])
        }
    return household_features, dict_learner, max_len