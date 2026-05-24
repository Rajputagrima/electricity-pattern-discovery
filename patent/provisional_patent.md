# Provisional Patent Application

**Title:** Unsupervised Electricity Consumption Pattern Discovery for Smart Grid Load Balancing

## Field
Smart grid analytics, unsupervised anomaly detection in time series.

## Background
Traditional methods require labeled fault data. Our invention uses motif mining on daily load curves to discover normal consumption patterns and detect anomalies without labels.

## Summary
Method that: (1) segments daily load profiles into variable-length motifs; (2) learns a sparse dictionary of typical motifs; (3) represents each household by motif frequency; (4) uses Isolation Forest to flag anomalous households.

## Independent Claims

**Claim 1:** A method for unsupervised detection of abnormal electricity consumption patterns comprising:
(a) collecting hourly or sub-hourly consumption data for a plurality of households over multiple days;
(b) normalizing each day's consumption curve;
(c) detecting change points in the curve using cumulative sum statistics;
(d) extracting variable-length subsequences between change points;
(e) learning a sparse dictionary of consumption motifs via mini‑batch dictionary learning;
(f) computing a motif frequency vector for each household;
(g) applying an Isolation Forest to the frequency vectors to identify outlier households;
(h) generating an alert for each identified household.

**Claim 2:** The method of claim 1, wherein the dictionary learning sparsity parameter is optimized to discover between 10 and 20 motifs.

**Claim 3:** The method of claim 1, further comprising reconstructing each day's curve from the dictionary and using the reconstruction error as an additional feature.

**Claim 4:** A system for real‑time load balancing comprising the method of claim 1, further comprising a dashboard that displays clustered consumption profiles and highlights anomalous households.

**Claim 5 (dependent):** The method of claim 1, wherein the change point threshold is adaptive based on local variance.