import json
import struct

import numpy as np
import pytest

from src import metric_scale


def _fixture(tmp_path):
    tag_corners = [
        np.array([0.0, 0.0, 5.0]),
        np.array([0.0, 1.0, 5.0]),
        np.array([1.0, 1.0, 5.0]),
        np.array([1.0, 0.0, 5.0]),
    ]
    tag_offsets = [np.array([0.0, 0.0, 0.0]), np.array([1.5, 0.0, 0.0])]
    sfm = {
        "views": [
            {"viewId": str(index)}
            for index in range(2)
        ],
        "structure": [],
    }
    features_folder = tmp_path / "features"
    features_folder.mkdir()
    for view_index in range(2):
        feature_rows = []
        descriptor_data = bytearray()
        for marker_index, offset in enumerate(tag_offsets):
            corners = [point + offset for point in tag_corners]
            feature_rows.append([sum(corner[axis] for corner in corners) / 4.0 for axis in range(2)])
            feature_rows.extend([[point[0], point[1]] for point in corners])
            for role in range(5):
                descriptor = bytearray(150)
                descriptor[role * 30 + 7] = 255
                descriptor_data.extend(descriptor)
            if view_index == 0:
                for corner_index, point in enumerate(corners):
                    feature_id = marker_index * 5 + corner_index + 1
                    sfm["structure"].append({
                        "landmarkId": marker_index * 4 + corner_index,
                        "descType": "APRILTAG16H5",
                        "X": point.tolist(),
                        "observations": [
                            {"observationId": str(observed_view), "featureId": feature_id}
                            for observed_view in range(2)
                        ],
                    })
        feature_path = features_folder / "{}.tag16h5.feat".format(view_index)
        feature_path.write_text(
            "".join("{} {} 1 0\n".format(*point) for point in feature_rows),
            encoding="utf-8",
        )
        descriptor_path = features_folder / "{}.tag16h5.desc".format(view_index)
        descriptor_path.write_bytes(struct.pack("<Q", len(feature_rows)) + descriptor_data)

    sfm_path = tmp_path / "input.sfm"
    sfm_path.write_text(json.dumps(sfm), encoding="utf-8")
    return sfm, sfm_path, features_folder


def test_estimates_scale_from_multi_view_tag_corners(tmp_path):
    sfm, _, features_folder = _fixture(tmp_path)

    result = metric_scale.estimate_metric_scale(sfm, str(features_folder), 0.25)

    assert result["scaleFactor"] == pytest.approx(0.25)
    assert result["medianTagSideLengthInSfmUnits"] == pytest.approx(1.0)
    assert result["measurementCount"] == 16
    assert result["completeTagCount"] == 4


def test_run_metric_scale_writes_report_and_scaled_obj(tmp_path):
    _, sfm_path, features_folder = _fixture(tmp_path)
    mesh_path = tmp_path / "mesh.obj"
    mesh_path.write_text("v 1 2 3\nv 0 0 0\nf 1 2 1\n", encoding="utf-8")
    output_report = tmp_path / "out" / "scale.json"
    output_mesh = tmp_path / "out" / "scaled.obj"

    result = metric_scale.run_metric_scale(
        str(sfm_path),
        str(features_folder),
        0.25,
        str(output_report),
        mesh_path=str(mesh_path),
        output_mesh_path=str(output_mesh),
    )

    assert result["scaledMeshPath"] == str(output_mesh)
    assert json.loads(output_report.read_text(encoding="utf-8"))["unit"] == "m"
    scaled_vertices = [
        [float(value) for value in line.split()[1:4]]
        for line in output_mesh.read_text(encoding="utf-8").splitlines()
        if line.startswith("v ")
    ]
    np.testing.assert_allclose(scaled_vertices, [[0.25, 0.5, 0.75], [0.0, 0.0, 0.0]])
    assert "f 1 2 1\n" in output_mesh.read_text(encoding="utf-8")
    assert mesh_path.read_text(encoding="utf-8") == "v 1 2 3\nv 0 0 0\nf 1 2 1\n"


def test_rejects_tag_landmarks_without_multi_view_observations(tmp_path):
    sfm, _, features_folder = _fixture(tmp_path)
    for landmark in sfm["structure"]:
        landmark["observations"] = landmark["observations"][:1]

    with pytest.raises(ValueError, match="No multi-view tag16h5 landmarks"):
        metric_scale.estimate_metric_scale(sfm, str(features_folder), 0.25)
