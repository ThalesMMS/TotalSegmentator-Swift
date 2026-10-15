# TotalSegmentator MLX

MLX bundles of the open [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) tasks, converted for
the Isis DICOM Viewer and downloaded by it on demand. The networks, their training and their weights are the
work of Jakob Wasserthal and the TotalSegmentator contributors. This repository only redistributes the
converted weights of the open (Apache-2.0) tasks, with attribution.

**Not a clinically validated product.** The conversion is compared with the official checkpoints on public
CT; that comparison is not a clinical validation.

## Contents

- `index.json`: for every bundle, the dataset, the tasks that use it, each file with its size, SHA-256 and
  download URL, the upstream source archive with its SHA-256, and a summary of the equivalence report.
- Release `{{RELEASE}}`: every file of every bundle as the asset `<dataset>-<dtype>-<file>`, and `index.json`.
  Each file can be downloaded, resumed and verified on its own.
- `LICENSE`: the Apache License 2.0 of TotalSegmentator, unchanged. `NOTICE`: attribution.

The task catalog follows upstream commit `{{UPSTREAM}}`. The Dataset297 bundle (`total fast`) ships inside
the app and is not published here. Datasets of supported tasks left out of a release are listed under
`deferred` in `index.json`, with the reason.

## Trust

The app does not trust `index.json`. It accepts a bundle only when every file matches the identity compiled
into the app; this index only tells it where to download. A new model needs a new app catalog.

## Equivalence

For each bundle, the MLX network with the converted weights is compared with the official PyTorch checkpoint:
logits on a patch of the public upstream CT, and label maps of the nnU-Net predictor on a crop of it (no TTA).
Every published bundle passes: label agreement of at least 99.5 %, Dice of at least 0.99 for every structure
of 100 voxels or more, and no structure missing. The per-fold figures are in `index.json`.

## Bundles

| Dataset | Name | Tasks | Precision | Size |
| --- | --- | --- | --- | --- |
{{BUNDLES}}
