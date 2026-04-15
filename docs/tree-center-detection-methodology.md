# Tree-Center Detection Methodology

## Scope

This document describes the **tree-center detection pipeline** implemented in `arboretum-ml`, with emphasis on the two architectures available in the codebase:

- `TreeCenterHeatmapCNN`
- `TreeCenterHeatmapUNet`

Both are defined in `src/arboretum_ml/training/tree_center_heatmap.py` and are trained on canopy height model (CHM) tiles stored through the cache builder in `src/arboretum_ml/data/tree_center_tile_cache.py`.

This document is intentionally focused on **tree detection / tree-center localization**. It does **not** describe the separate DBH regression pipeline.

## Problem Formulation

The task is formulated as **dense heatmap prediction** from CHM-derived raster tiles.

- Input: a square CHM tile centered on a tree neighborhood.
- Output: a heatmap in which local maxima correspond to predicted tree centers.
- In the current species-aware implementation, the output is a **27-channel species heatmap**, where each channel represents one modeled species class or the fallback `"Other / unknown"` class.

The core idea is that the network does not directly regress point coordinates. Instead, it learns to predict a smooth spatial response field, which is then decoded into peaks.

## Code Provenance

The main files used to build this methodology are:

- `src/arboretum_ml/training/tree_center_heatmap.py`
- `src/arboretum_ml/data/tree_center_tile_cache.py`
- `src/arboretum_ml/data/tree_center_dataset.py`
- `src/arboretum_ml/training/splits.py`
- `src/arboretum_ml/config/species.py`
- `runs/tree_center_heatmap/sweeps/tree_center_sweep_multi_6sets_20260326_104430_090_summary.json`
- `runs/tree_center_heatmap/sweeps/tree_center_sweep_multi_6sets_20260326_111724_706_summary.json`

## Development Sequence in This Repository

The experiment record in `runs/tree_center_heatmap/` shows a clear development sequence:

1. A large **encoder-decoder CNN** was trained first as a tree-center detector.
2. A **U-Net** variant was then introduced using the same CHM feature stack and the same backbone width presets.
3. A focused **architecture sweep** compared `xl`, `xxl`, and `xxxl` U-Net backbones.
4. A second **loss-weight sweep** fixed the `xxxl` U-Net and tuned the positive/background loss balance.

This is important for thesis writing because it means the final U-Net did not appear as an arbitrary choice. It emerged from an iterative process:

- first establishing a CNN baseline,
- then introducing explicit U-Net skip connections,
- then selecting the widest backbone (`xxxl`) through a sweep,
- then tuning the loss configuration with another sweep.

## Dataset and Spatial Sampling

### Processed stands

The recorded multi-stand tree-center experiments use the following processed datasets:

- `1109a_2026-03-10`
- `1110a_2026-03-10`
- `1117b_2026-03-10`
- `1128b_2026-03-10`
- `1191a_2026-03-10`
- `1201a_2026-03-10`

### Tile generation

Tiles are created by `prepare_tree_center_tile_cache(...)`.

For each indexed tree position:

1. The CHM raster is loaded from `chm_path`.
2. A square tile of odd size `tile_size` is extracted around the tree center.
3. If the tile extends outside the raster boundary, the missing area is zero-padded.
4. A `valid_mask` is created so padded pixels can be ignored later.

The default and final standardized tile size used in the recorded sweeps is:

- `tile_size = 75`

### Multi-tree target windows

The detector is not trained on isolated single-tree crops. Instead, each tile contains **all trees that fall inside the extracted window**.

The cache builder:

- finds all trees inside the spatial extent of the tile,
- converts their positions to local tile coordinates,
- stores all target points in `target_points_json`,
- stores species-aware target records in `target_records_json`.

Duplicate spatial windows are removed using a `seen_windows` key, so repeated anchors that generate the same tile are not duplicated in the cache.

### Representative anchor row

When multiple trees fall inside the same tile, the cache keeps one representative row:

- the row closest to the tile center is chosen as the representative anchor,
- but the tile still contains all target trees for supervision.

This is useful to mention in a thesis because the supervision is **window-based**, not just **single-anchor-based**.

## Ground-Truth Heatmap Construction

### Center heatmap

The target heatmap is created by placing a Gaussian kernel at each tree center:

```text
H(x, y) = max_i exp(-((x - x_i)^2 + (y - y_i)^2) / (2 * sigma_i^2))
```

The maximum is taken across trees so overlapping responses do not sum uncontrollably.

### Dynamic Gaussian width

The implementation supports fixed or dynamic Gaussian widths. The current default and the recorded sweep settings use:

- `heatmap_sigma_mode = dynamic`
- `heatmap_sigma_px = 2.0`
- `heatmap_sigma_min_px = 0.8`
- `heatmap_sigma_distance_scale = 0.35`

For dynamic sigma, each tree gets its own width based on the nearest neighboring tree:

```text
sigma_i = min(sigma_base, max(sigma_min, nearest_neighbor_distance_i * distance_scale))
```

This is methodologically important because it narrows the supervision peak in dense neighborhoods and avoids excessive overlap between adjacent crowns.

### Species-aware target heatmaps

In the current implementation, a second target tensor is built:

- one channel per modeled species class,
- plus one fallback channel for `"Other / unknown"`.

This gives:

- `output_channels = 27`

Each target tree is written into the correct species channel using the same Gaussian construction.

## Input Representation

### Raw raster source

The source raster is the CHM tile. Training is performed from the **raw tile** (`normalize_mode="none"` in the dataset), and all feature engineering is computed on the fly inside the training pipeline.

### CHM-derived feature stack

The tree-center detector does not consume only the raw CHM. It consumes a **9-channel engineered feature stack**:

| Key | Meaning | Implementation summary |
| --- | --- | --- |
| `zscore` | local z-score height map | `(image - mean) / std`, computed with mask-aware statistics |
| `minmax` | local min-max scaling | `(image - min) / (max - min)` with mask-aware bounds |
| `gradient` | edge strength | Sobel gradient magnitude on the z-scored tile |
| `prominence_5` | local prominence | positive part of `zscore - local_average_5x5` |
| `prominence_11` | local prominence at larger scale | positive part of `zscore - local_average_11x11` |
| `dog_1p2_2p4` | blob response | difference of Gaussian blurs with `sigma=1.2` and `2.4` |
| `dog_2p4_4p8` | blob response at coarser scale | difference of Gaussian blurs with `sigma=2.4` and `4.8` |
| `convexity` | crown-like curvature | positive part of the negative Laplacian of a blurred tile |
| `radial_symmetry` | local crown-center symmetry | divergence-based radial response from normalized gradients |

All feature maps are mask-aware, so padded pixels do not distort mean, standard deviation, blur, or local averages.

### Valid-mask channel

The valid-mask is also appended as an additional channel:

- `+1` channel for `valid_mask`

This tells the model which pixels come from the true raster and which come from padding.

### Species-context channels

If species context is available, the tile stores a **normalized species distribution vector** for all trees inside the tile.

- dimension: `27`
- mode in saved metrics: `tile_mix_distribution`

This vector is broadcast spatially into constant feature planes and concatenated to the raster features.

### Effective input dimensionality

For the current species-aware tree-center runs:

- raster channels: `9`
- valid-mask channel: `1`
- species-context channels: `27`
- total input channels: `37`

## Architecture Family

### Shared backbone width presets

Both the `CNN` and `U-Net` use the same shared width presets:

| Variant | Channel schedule | Dropout |
| --- | --- | --- |
| `small` | `[16, 32, 64]` | `0.20` |
| `medium` | `[24, 48, 96]` | `0.25` |
| `large` | `[32, 64, 128, 192]` | `0.30` |
| `xl` | `[40, 80, 160, 192]` | `0.30` |
| `xxl` | `[48, 96, 192, 256]` | `0.35` |
| `xxxl` | `[64, 128, 256, 320]` | `0.40` |

Important implementation note:

- the shared variant table also carries a `hidden_dim` value because it is reused elsewhere in the repository,
- but **the tree-center CNN and U-Net do not use a dense hidden layer**,
- therefore, for tree detection, the meaningful architecture controls are the **channel schedule** and **dropout**.

### Parameter counts for the current species-aware formulation

The following parameter counts were computed from the current code using:

- `image_channels = 9`
- `valid_mask = on`
- `species_feature_dim = 27`
- `output_channels = 27`

| Architecture | Variant | Parameters |
| --- | --- | ---: |
| CNN | `xl` | 5,414,779 |
| CNN | `xxl` | 9,114,587 |
| CNN | `xxxl` | 14,699,291 |
| U-Net | `xl` | 5,452,499 |
| U-Net | `xxl` | 9,130,923 |
| U-Net | `xxxl` | 14,766,107 |

## TreeCenterHeatmapCNN Architecture

### Structural idea

`TreeCenterHeatmapCNN` is an **encoder-decoder convolutional network with skip concatenation**, but without transposed-convolution upsampling and without batch normalization.

It contains:

- repeated `ConvBlock`s in the encoder,
- max-pooling between encoder stages,
- a bottleneck with doubled channel width,
- bilinear upsampling in the decoder,
- skip concatenation from encoder to decoder,
- a `1x1` output head.

Each `ConvBlock` contains:

- `Conv2d(3x3)`
- `ReLU`
- `Conv2d(3x3)`
- `ReLU`
- optional `Dropout2d`

### Exact `xxxl` CNN shape progression for the current setup

This is the exact shape flow for the current species-aware `xxxl` detector with a `75x75` tile:

| Stage | Output shape |
| --- | --- |
| context input | `37 x 75 x 75` |
| encoder 1 | `64 x 75 x 75` |
| pool 1 | `64 x 37 x 37` |
| encoder 2 | `128 x 37 x 37` |
| pool 2 | `128 x 18 x 18` |
| encoder 3 | `256 x 18 x 18` |
| pool 3 | `256 x 9 x 9` |
| encoder 4 | `320 x 9 x 9` |
| bottleneck | `640 x 9 x 9` |
| decoder 1 merge | `960 x 9 x 9` |
| decoder 1 output | `320 x 9 x 9` |
| decoder 2 merge | `576 x 18 x 18` |
| decoder 2 output | `256 x 18 x 18` |
| decoder 3 merge | `384 x 37 x 37` |
| decoder 3 output | `128 x 37 x 37` |
| decoder 4 merge | `192 x 75 x 75` |
| decoder 4 output | `64 x 75 x 75` |
| output head | `27 x 75 x 75` |

### Interpretation

The CNN variant keeps the bottleneck at `9 x 9` for a `75 x 75` input because the last encoder stage is not pooled before the bottleneck. This makes it a relatively high-resolution encoder-decoder model.

## TreeCenterHeatmapUNet Architecture

### Structural idea

`TreeCenterHeatmapUNet` is the more explicitly classical U-Net formulation. Relative to the CNN version, it introduces:

- a dedicated stem block,
- batch normalization inside all blocks,
- deeper downsampling before the bottleneck,
- `ConvTranspose2d` upsampling,
- explicit U-Net skip fusion at every resolution level.

Each U-Net `ConvBlock` contains:

- `Conv2d(3x3)`
- `BatchNorm2d`
- `ReLU`
- `Conv2d(3x3)`
- `BatchNorm2d`
- `ReLU`
- optional `Dropout2d`

The stem, encoder, bottleneck, and decoder do not all use the same dropout strength:

- stem: `dropout * 0.35`
- encoder: `dropout * 0.45`
- bottleneck: `max(dropout, 0.1)`
- decoder: `dropout * 0.35`

For `xxxl`, where base dropout is `0.40`, this means:

- stem dropout: `0.14`
- encoder dropout: `0.18`
- bottleneck dropout: `0.40`
- decoder dropout: `0.14`

### Exact `xxxl` U-Net shape progression for the current setup

For the same `37 x 75 x 75` input:

| Stage | Output shape |
| --- | --- |
| context input | `37 x 75 x 75` |
| stem | `64 x 75 x 75` |
| encoder 1 | `128 x 37 x 37` |
| encoder 2 | `256 x 18 x 18` |
| encoder 3 | `320 x 9 x 9` |
| bottleneck | `640 x 4 x 4` |
| decoder 4 output | `320 x 9 x 9` |
| decoder 3 output | `256 x 18 x 18` |
| decoder 2 output | `128 x 37 x 37` |
| decoder 1 output | `64 x 75 x 75` |
| output head | `27 x 75 x 75` |

### Odd-size alignment

Because the input tile size is odd (`75`), spatial sizes become:

- `75 -> 37 -> 18 -> 9 -> 4`

During decoding, the transposed convolutions do not always land exactly on the skip-connection size. The implementation therefore uses interpolation as needed to guarantee exact spatial alignment before concatenation.

This is a useful implementation detail to mention because it explains how the U-Net preserves skip connectivity despite odd-sized inputs.

## Difference Between the CNN and the U-Net

The two tree-center models share the same:

- raster feature stack,
- valid-mask handling,
- optional species context,
- output head idea,
- heatmap supervision,
- evaluation protocol.

They differ in the following architectural choices:

| Design choice | CNN | U-Net |
| --- | --- | --- |
| Stem block | no dedicated stem | dedicated stem block |
| Batch normalization | no | yes |
| Bottleneck resolution for `75x75` input | `9x9` | `4x4` |
| Upsampling | bilinear interpolation | transposed convolution + interpolation when needed |
| Skip path style | skip concatenation in encoder-decoder CNN | classical U-Net skip structure |

In practical thesis language:

- the **CNN** is a lighter encoder-decoder baseline,
- the **U-Net** is the more explicitly multi-scale architecture with stronger low-level feature reuse.

## Training Objective

### Loss function

Training uses a masked combination of:

- weighted binary cross-entropy with logits,
- focal reweighting,
- Dice loss.

In code, this is implemented as:

```text
loss = masked_weighted_BCE_with_logits + dice_weight * dice_loss
```

where the BCE term is further reweighted by:

- `positive_loss_weight`
- `background_loss_weight`
- `focal_gamma`

The positive and background pixels do not contribute equally. Positive heatmap pixels are upweighted to compensate for the strong class imbalance between sparse tree centers and extensive background.

### Current best sweep loss configuration

The best run in the March 26 loss-weight sweep used:

- `positive_loss_weight = 8.0`
- `background_loss_weight = 1.0`
- `dice_loss_weight = 0.45`
- `focal_gamma = 1.5`

### Masked loss

If a tile contains padded border pixels, the valid-mask is used to:

- exclude invalid pixels from the BCE average,
- zero out invalid contributions in the Dice term.

This prevents border padding from biasing the model.

## Data Augmentation

The augmentation pipeline is deliberately simple and geometrically safe for CHM rasters:

- random horizontal flip with probability `0.5`
- random vertical flip with probability `0.5`
- random rotation by `0`, `90`, `180`, or `270` degrees

The image, target heatmap, and valid-mask are transformed together.

## Peak Decoding and Inference

The model outputs logits. During evaluation and inference:

1. Sigmoid is applied to convert logits to heatmap probabilities.
2. For multi-species output, the detection map is collapsed by taking the maximum over channels.
3. Peaks are extracted with a local-maximum filter.
4. Peaks below the confidence threshold are removed.

The recorded best settings use:

- `peak_threshold = 0.20`
- `min_peak_distance_px = 3`

For the multi-species model, species assignment is determined at each detected peak by applying a softmax over the channel logits at the peak location.

## Evaluation Protocol

### Point matching

Predicted peaks are matched to ground-truth tree centers with a greedy nearest-neighbor procedure within:

- `3 px` tolerance

### Localization metrics

The main localization metrics are:

- mean center distance in pixels
- recall at `3 px`
- precision at `3 px`
- F1 at `3 px`
- average precision at `3 px`

### Species metrics

When species-aware targets are available, the pipeline also computes:

- species accuracy at `3 px`
- species recall at `3 px`
- species precision at `3 px`

### Best-epoch selection inside one training run

The best epoch is selected by a combined validation ranking metric:

```text
ranking =
    center_distance_px
    + (1 - recall_3px) * recall_weight
    + (1 - precision_3px) * precision_weight
    + (1 - species_accuracy_3px) * species_weight
```

The default weights used in the recorded tree-center runs are:

- `recall_weight = 6.0`
- `precision_weight = 2.5`
- `species_weight = 1.5`

This means recall is penalized most strongly, which makes sense for a detector intended to avoid missed trees.

## Train/Validation/Test Splitting

The repository supports random plot splits and leave-one-stand-out evaluation. The key thesis experiments use:

- `split_mode = holdout_stand`

For the recorded multi-stand experiments:

- holdout stand: `1109a`
- training stands: `1110a`, `1117b`, `1128b`, `1191a`, `1201a`

For the best March 26 sweep runs, the split sizes were:

- train tiles: `73`
- inner-validation tiles: `12`
- holdout tiles: `19`

The holdout stand is never used for training or model selection.

## Sweep Methodology

### Sweep 1: architecture-width sweep

Recorded file:

- `runs/tree_center_heatmap/sweeps/tree_center_sweep_multi_6sets_20260326_104430_090_summary.json`

This sweep compared:

- `U-Net xl`
- `U-Net xxl`
- `U-Net xxxl`

All three runs used the same general training setup, and only the backbone width changed.

Results:

| Variant | Holdout center distance (px) | Recall@3px | Precision@3px | AP@3px | Species accuracy@3px |
| --- | ---: | ---: | ---: | ---: | ---: |
| `xl` | 1.3362 | 0.8880 | 0.8027 | 0.8602 | 0.9510 |
| `xxl` | 1.3032 | 0.8817 | 0.7871 | 0.8620 | 0.9555 |
| `xxxl` | 1.2421 | 0.8995 | 0.7688 | 0.8753 | 0.9619 |

Conclusion:

- the widest tested U-Net backbone, `xxxl`, gave the best holdout localization score,
- so subsequent experiments fixed the architecture at `xxxl`.

### Sweep 2: loss-balance sweep on the selected `xxxl` U-Net

Recorded file:

- `runs/tree_center_heatmap/sweeps/tree_center_sweep_multi_6sets_20260326_111724_706_summary.json`

This sweep fixed:

- `model_architecture = unet`
- `cnn_variant = xxxl`
- `tile_size = 75`
- `batch_size = 32`
- `epochs = 500`
- `learning_rate = 0.001`
- `optimizer = adam`
- `heatmap_sigma_px = 2.0`
- `heatmap_sigma_mode = dynamic`
- `heatmap_sigma_min_px = 0.8`
- `heatmap_sigma_distance_scale = 0.35`
- `peak_threshold = 0.20`

and varied:

- `positive_loss_weight in {6.0, 8.0, 10.0}`
- `background_loss_weight in {1.0, 1.2, 1.4}`

Best sweep run:

- run name: `tree_center_sweep_multi_6sets_20260326_111724_706_004`
- architecture: `U-Net xxxl`
- best epoch: `134`
- holdout center distance: `1.2170 px`
- holdout recall@3px: `0.9020`
- holdout precision@3px: `0.8044`
- holdout AP@3px: `0.8769`
- selected loss weights: `positive=8.0`, `background=1.0`, `dice=0.45`, `focal_gamma=1.5`

## How the Final Standardized Tree Detector Was Created

The methodology embodied by the repository can therefore be described as:

1. Build tree-center tile caches from refined tree positions.
2. Represent each tile by a 9-channel CHM feature stack.
3. Append a valid-mask channel and a tile-level species-mixture context vector.
4. Train a heatmap detector to predict Gaussian center responses.
5. Evaluate with leave-one-stand-out validation.
6. Compare architecture widths and select the widest tested U-Net (`xxxl`).
7. Tune the heatmap-loss balance with a second sweep.
8. Keep the model checkpoint from the best validation epoch according to the weighted ranking metric.

That sequence is the clearest thesis description of how the final tree-center U-Net was produced.

## Note on the Earlier CNN Baseline

The repository also contains an earlier saved tree-center run:

- `runs/tree_center_heatmap/#1 big tree center model LOO 1109_metrics.json`

This run is useful as evidence that the project began with a large CNN-style detector, but it predates the current fully standardized metadata format:

- the architecture field is implicit rather than explicitly stored as `cnn`,
- the saved metadata does not expose the current multi-species output description as clearly as the later U-Net runs,
- it is therefore best treated as an earlier baseline stage in the project rather than the cleanest final thesis configuration.

For thesis reporting, the two March 26 sweep summaries are the strongest reproducible record of architecture selection.

## Thesis-Ready Short Methodology Text

The tree detection task was formulated as dense heatmap prediction from canopy height model tiles. For each extracted `75 x 75` CHM tile, a nine-channel feature stack was computed, consisting of z-score normalized height, min-max scaled height, gradient magnitude, two local prominence maps, two difference-of-Gaussian maps, a convexity map, and a radial symmetry map. A binary valid-mask channel and a tile-level species-distribution context vector were concatenated with these raster features before network input. Ground truth was represented as Gaussian heatmaps centered at all tree positions within the tile, using a dynamic Gaussian width that depended on the nearest neighboring tree to reduce overlap in dense stands.

Two detector architectures were implemented: an encoder-decoder CNN baseline and a U-Net. Both used the same feature stack and supervision strategy, while the U-Net added batch normalization, deeper multi-scale downsampling, and transposed-convolution upsampling with skip connections. Architecture selection was performed with a leave-one-stand-out sweep on six processed stands, holding out stand `1109a` for testing. A first sweep compared `xl`, `xxl`, and `xxxl` U-Net backbones and selected the `xxxl` variant. A second sweep fixed this architecture and optimized the loss weighting, resulting in a final standardized configuration with `positive_loss_weight=8.0`, `background_loss_weight=1.0`, `dice_loss_weight=0.45`, `focal_gamma=1.5`, and a detection threshold of `0.20`.
