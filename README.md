# mrTagScale Meshroom plugin

`TagScale` estimates metric scale from `tag16h5` features extracted by Meshroom's `FeatureExtraction` node. It links the feature IDs of detected tag corners to their 3D landmarks in the `StructureFromMotion` output, compares adjacent reconstructed corners with the known tag side length, and reports meters per SfM unit. An optional OBJ input is copied and scaled without modifying the source.

Connect the node's **Features Folder** to the output folder of a `FeatureExtraction` node configured with `tag16h5`. It reads matching `.tag16h5.feat` and `.tag16h5.desc` files directly; no intermediate JSON file is needed.

## Installation

Install the plugin through Meshroom's plugin manager, or add this directory to `MESHROOM_PLUGINS_PATH`. The `TagScale` node appears in the **Metrology** category. Dependencies are declared in `pyproject.toml`.

The SfMData input must be the `StructureFromMotion` output generated from the same views and `FeatureExtraction` results (including `tag16h5` features). Each tag corner landmark must have observations in at least two views. JSON `.sfm`/`.json` files are read directly; other AliceVision formats require Meshroom's `pyalicevision` Python module.

## AliceVision tag16h5 features

The feature folder contains one file pair per view, named `<viewId>.tag16h5.feat` and `<viewId>.tag16h5.desc`. The text `.feat` file stores one point per line (`x y scale orientation`); the binary `.desc` file stores the matching tag ID and point role. `TagScale` extracts the four canonical tag corners and ignores each tag's center point.

`Tag Side Length (m)` is the distance between adjacent **outer** tag corners, in meters. The estimated scale is robustly aggregated from all reconstructed tag edges.

## Inputs

| Parameter | Description |
|---|---|
| SfMData | `StructureFromMotion` output with multi-view tag landmarks from the same feature folder |
| Features Folder | Output folder from `FeatureExtraction` using `tag16h5` |
| Tag Side Length (m) | Known side length between adjacent outer corners |
| Mesh (OBJ, optional) | Optional unscaled reconstructed OBJ mesh |

## Outputs

| Parameter | Description |
|---|---|
| Scale Report | `metricScale.json`, including meters per SfM unit and measurement count |
| Scaled Mesh | `scaledMesh.obj`, produced only when an OBJ input is connected |

Only OBJ mesh scaling is currently supported. Unsupported mesh formats are reported explicitly.

## Development

Run the unit tests from this directory:

```bash
uv run --with pytest python -m pytest -q
```
