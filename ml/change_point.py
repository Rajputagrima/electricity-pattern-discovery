import numpy as np

def detect_change_points_cusum(series, threshold=1.0, min_distance=3):
    if len(series) < min_distance:
        return []
    mean = np.mean(series)
    cusum_pos = np.zeros(len(series))
    cusum_neg = np.zeros(len(series))
    change_points = []
    for i in range(1, len(series)):
        cusum_pos[i] = max(0, cusum_pos[i-1] + (series[i] - mean - threshold))
        cusum_neg[i] = max(0, cusum_neg[i-1] + (mean - series[i] - threshold))
        if cusum_pos[i] > threshold or cusum_neg[i] > threshold:
            change_points.append(i)
            cusum_pos[i] = 0
            cusum_neg[i] = 0
    filtered = []
    for cp in change_points:
        if not filtered or cp - filtered[-1] >= min_distance:
            filtered.append(cp)
    return filtered

def extract_variable_length_subsequences(series, change_points, min_len=3):
    segments = []
    start = 0
    for cp in change_points:
        if cp - start >= min_len:
            segments.append(series[start:cp])
        start = cp
    if len(series) - start >= min_len:
        segments.append(series[start:])
    return segments