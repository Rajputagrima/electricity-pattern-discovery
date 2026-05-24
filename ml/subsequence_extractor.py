import numpy as np
from ml.change_point import detect_change_points_cusum, extract_variable_length_subsequences

def get_all_subsequences(daily_curves_dict, min_len=4):
    all_segments = []
    for household, data in daily_curves_dict.items():
        for curve in data['curves']:
            if np.std(curve) > 1e-6:
                curve_norm = (curve - np.mean(curve)) / np.std(curve)
            else:
                curve_norm = curve
            change_points = detect_change_points_cusum(curve_norm, threshold=0.8, min_distance=min_len)
            segments = extract_variable_length_subsequences(curve_norm, change_points, min_len=min_len)
            all_segments.extend(segments)
    return all_segments