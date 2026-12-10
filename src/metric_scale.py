"""Metric scale estimation from multi-view fiducial-tag corner observations."""

import json
import math
import os
import tempfile

import numpy as np

TAG16H5_TAG_COUNT = 30
TAG16H5_POINTS_PER_TAG = 5
TAG16H5_DESCRIPTOR_WIDTH = TAG16H5_TAG_COUNT * TAG16H5_POINTS_PER_TAG


def _vector3(value, label):
    if isinstance(value, dict):
        values = [value.get(axis) for axis in ("x", "y", "z")]
    else:
        values = value
    try:
        result = np.asarray(values, dtype=float).reshape(3)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must contain three numeric values.".format(label)) from exc
    if not np.all(np.isfinite(result)):
        raise ValueError("{} must contain finite values.".format(label))
    return result


def _load_sfm(sfm_path, temporary_folder):
    extension = os.path.splitext(sfm_path)[1].lower()
    if extension in (".sfm", ".json"):
        with open(sfm_path, encoding="utf-8") as sfm_file:
            return json.load(sfm_file)

    try:
        from pyalicevision import sfmData, sfmDataIO
    except ImportError as exc:
        raise RuntimeError(
            "SfMData format '{}' requires pyalicevision; use a JSON .sfm/.json file otherwise.".format(
                extension
            )
        ) from exc

    data = sfmData.SfMData()
    if not sfmDataIO.load(data, sfm_path, sfmDataIO.ALL):
        raise RuntimeError("Cannot load the SfMData: '{}'.".format(sfm_path))

    os.makedirs(temporary_folder, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(suffix=".sfm", dir=temporary_folder)
    os.close(descriptor)
    try:
        if not sfmDataIO.save(data, temporary_path, sfmDataIO.ALL):
            raise RuntimeError("Cannot convert the SfMData to JSON: '{}'.".format(sfm_path))
        with open(temporary_path, encoding="utf-8") as sfm_file:
            return json.load(sfm_file)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _read_feature_file(path):
    features = []
    with open(path, encoding="utf-8") as feature_file:
        for line_number, line in enumerate(feature_file, 1):
            values = line.split()
            if not values:
                continue
            if len(values) != 4:
                raise ValueError(
                    "Invalid tag feature at {}:{}; expected x, y, scale and orientation.".format(
                        path, line_number
                    )
                )
            try:
                feature = np.asarray(values, dtype=float)
            except ValueError as exc:
                raise ValueError("Non-numeric tag feature at {}:{}.".format(path, line_number)) from exc
            if not np.all(np.isfinite(feature)):
                raise ValueError("Non-finite tag feature at {}:{}.".format(path, line_number))
            features.append(feature[:2])
    return features


def _read_tag_descriptors(path, feature_count):
    with open(path, "rb") as descriptor_file:
        data = descriptor_file.read()
    for header_size in (8, 4):
        if len(data) < header_size:
            continue
        descriptor_count = int.from_bytes(data[:header_size], byteorder="little")
        if (
            descriptor_count == feature_count
            and len(data) == header_size + descriptor_count * TAG16H5_DESCRIPTOR_WIDTH
        ):
            start = header_size
            return [
                data[
                    start + index * TAG16H5_DESCRIPTOR_WIDTH:
                    start + (index + 1) * TAG16H5_DESCRIPTOR_WIDTH
                ]
                for index in range(descriptor_count)
            ]
    raise ValueError(
        "Invalid tag16h5 descriptor file '{}': count or payload size does not match its .feat file.".format(path)
    )


def _load_tag_features(features_folder, sfm_view_ids):
    if not os.path.isdir(features_folder):
        raise NotADirectoryError("FeatureExtraction folder does not exist: '{}'.".format(features_folder))
    feature_suffix = ".tag16h5.feat"
    descriptor_suffix = ".tag16h5.desc"
    feature_paths = sorted(
        os.path.join(features_folder, name)
        for name in os.listdir(features_folder)
        if name.endswith(feature_suffix) and os.path.isfile(os.path.join(features_folder, name))
    )
    if not feature_paths:
        raise FileNotFoundError(
            "No '*.tag16h5.feat' files found in FeatureExtraction folder: '{}'.".format(features_folder)
        )

    detections_by_view = {}
    for feature_path in feature_paths:
        filename = os.path.basename(feature_path)
        view_id = filename[:-len(feature_suffix)]
        if view_id not in sfm_view_ids:
            raise ValueError(
                "Feature file '{}' does not match a viewId in the input SfMData.".format(filename)
            )
        descriptor_path = os.path.join(
            features_folder,
            filename[:-len(feature_suffix)] + descriptor_suffix,
        )
        if not os.path.isfile(descriptor_path):
            raise FileNotFoundError("Matching tag descriptor file does not exist: '{}'.".format(descriptor_path))

        features = _read_feature_file(feature_path)
        descriptors = _read_tag_descriptors(descriptor_path, len(features))
        if len(features) % TAG16H5_POINTS_PER_TAG:
            raise ValueError(
                "Feature file '{}' does not contain complete five-point tag detections.".format(filename)
            )
        detections = []
        for feature_index, descriptor in enumerate(descriptors):
            active_indices = [index for index, value in enumerate(descriptor) if value]
            if len(active_indices) != 1 or descriptor[active_indices[0]] != 255:
                raise ValueError(
                    "Invalid tag16h5 descriptor in '{}' for feature {}.".format(filename, feature_index)
                )

        # AliceVision stores each detection as its center followed by four corners.
        for group_start in range(0, len(descriptors), TAG16H5_POINTS_PER_TAG):
            group_descriptors = descriptors[
                group_start:group_start + TAG16H5_POINTS_PER_TAG
            ]
            decoded = []
            for record in group_descriptors:
                active_index = next(index for index, value in enumerate(record) if value)
                decoded.append(divmod(active_index, TAG16H5_TAG_COUNT))
            tag_ids = {tag_id for _, tag_id in decoded}
            roles = [role for role, _ in decoded]
            if len(tag_ids) != 1 or roles != [0, 1, 2, 3, 4]:
                raise ValueError(
                    "Invalid tag16h5 detection group in '{}' at feature {}.".format(filename, group_start)
                )
            detections.append({
                "tagId": decoded[0][1],
                "cornerFeatureIds": [group_start + index for index in range(1, 5)],
            })
        detections_by_view[view_id] = detections
    return detections_by_view


def _tag_landmark_points(sfm):
    structure = sfm.get("structure")
    if not isinstance(structure, list) or not structure:
        raise ValueError(
            "SfMData has no 3D structure; connect the StructureFromMotion output that used these tag features."
        )

    points_by_feature = {}
    ambiguous_features = set()
    tag_landmark_count = 0
    for landmark in structure:
        describer = str(landmark.get("descType", "")).lower()
        if "tag16h5" not in describer:
            continue
        tag_landmark_count += 1
        observations = landmark.get("observations")
        if not isinstance(observations, list):
            continue
        unique_views = {str(observation.get("observationId", "")) for observation in observations}
        if len(unique_views) < 2:
            continue
        point = _vector3(landmark.get("X"), "Tag landmark {}".format(landmark.get("landmarkId", "?")))
        for observation in observations:
            if "featureId" not in observation or "observationId" not in observation:
                raise ValueError(
                    "Tag landmark observations must include observationId and featureId; "
                    "use SfMData with feature observations."
                )
            try:
                feature_id = int(observation["featureId"])
            except (TypeError, ValueError) as exc:
                raise ValueError("Tag landmark featureId must be an integer.") from exc
            key = (str(observation["observationId"]), feature_id)
            previous = points_by_feature.get(key)
            if previous is not None and not np.allclose(previous, point, rtol=1e-6, atol=1e-9):
                ambiguous_features.add(key)
            else:
                points_by_feature[key] = point

    for key in ambiguous_features:
        points_by_feature.pop(key, None)
    if not tag_landmark_count or not points_by_feature:
        raise ValueError(
            "No multi-view tag16h5 landmarks found in SfMData; run FeatureMatching and StructureFromMotion "
            "with the tag16h5 feature folder."
        )
    return points_by_feature


def estimate_metric_scale(sfm, features_folder, tag_side_length_meters):
    if not math.isfinite(tag_side_length_meters) or tag_side_length_meters <= 0:
        raise ValueError("Tag side length must be a finite positive value in meters.")
    views = sfm.get("views")
    if not isinstance(views, list) or not views:
        raise ValueError("Input SfMData contains no views.")
    sfm_view_ids = {str(view.get("viewId", "")) for view in sfm["views"]}
    detections_by_view = _load_tag_features(features_folder, sfm_view_ids)
    landmark_points = _tag_landmark_points(sfm)

    side_lengths = []
    complete_tag_count = 0
    for view_id, detections in detections_by_view.items():
        for detection in detections:
            corners = [
                landmark_points.get((view_id, feature_id))
                for feature_id in detection["cornerFeatureIds"]
            ]
            if any(point is None for point in corners):
                continue
            complete_tag_count += 1
            for corner_index in range(4):
                next_index = (corner_index + 1) % 4
                side_length = float(np.linalg.norm(corners[corner_index] - corners[next_index]))
                if not math.isfinite(side_length) or side_length <= 0:
                    raise ValueError(
                        "Tag {} in view {} has a degenerate reconstructed edge.".format(
                            detection["tagId"], view_id
                        )
                    )
                side_lengths.append(side_length)
    if not side_lengths:
        raise ValueError(
            "No tag detection has four corners linked to multi-view SfM landmarks; check the FeatureExtraction "
            "and StructureFromMotion inputs."
        )

    median_side_length = float(np.median(side_lengths))
    return {
        "scaleFactor": tag_side_length_meters / median_side_length,
        "tagSideLengthMeters": float(tag_side_length_meters),
        "medianTagSideLengthInSfmUnits": median_side_length,
        "measurementCount": len(side_lengths),
        "completeTagCount": complete_tag_count,
    }


def _scale_obj(input_path, output_path, scale_factor):
    with open(input_path, encoding="utf-8") as mesh_file:
        lines = mesh_file.readlines()
    vertex_count = 0
    output_lines = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("v "):
            parts = stripped.split()
            if len(parts) < 4:
                raise ValueError("Invalid vertex record in OBJ mesh: {}".format(line.rstrip()))
            try:
                xyz = [float(parts[index]) * scale_factor for index in (1, 2, 3)]
            except ValueError as exc:
                raise ValueError("Invalid vertex coordinates in OBJ mesh: {}".format(line.rstrip())) from exc
            if not all(math.isfinite(value) for value in xyz):
                raise ValueError("OBJ mesh contains non-finite vertex coordinates.")
            parts[1:4] = [format(value, ".17g") for value in xyz]
            prefix = line[:len(line) - len(stripped)]
            output_lines.append(prefix + " ".join(parts) + ("\n" if line.endswith("\n") else ""))
            vertex_count += 1
        else:
            output_lines.append(line)
    if vertex_count == 0:
        raise ValueError("Input OBJ mesh contains no vertices.")
    with open(output_path, "w", encoding="utf-8") as mesh_file:
        mesh_file.writelines(output_lines)


def run_metric_scale(
    sfm_path,
    features_folder,
    tag_side_length_meters,
    output_scale_path,
    mesh_path=None,
    output_mesh_path=None,
):
    if not sfm_path or not os.path.isfile(sfm_path):
        raise FileNotFoundError("Input SfMData does not exist: '{}'.".format(sfm_path))
    if not features_folder or not os.path.isdir(features_folder):
        raise NotADirectoryError("FeatureExtraction folder does not exist: '{}'.".format(features_folder))

    output_folder = os.path.dirname(os.path.abspath(output_scale_path))
    os.makedirs(output_folder, exist_ok=True)
    sfm = _load_sfm(sfm_path, output_folder)
    result = estimate_metric_scale(sfm, features_folder, float(tag_side_length_meters))

    mesh_output = None
    if mesh_path:
        if not os.path.isfile(mesh_path):
            raise FileNotFoundError("Input mesh does not exist: '{}'.".format(mesh_path))
        if os.path.splitext(mesh_path)[1].lower() != ".obj":
            raise ValueError("Only OBJ meshes can currently be scaled.")
        if not output_mesh_path:
            raise ValueError("An output mesh path is required when a mesh is provided.")
        if os.path.abspath(mesh_path) == os.path.abspath(output_mesh_path):
            raise ValueError("The scaled mesh output must not overwrite the input mesh.")
        os.makedirs(os.path.dirname(os.path.abspath(output_mesh_path)), exist_ok=True)
        _scale_obj(mesh_path, output_mesh_path, result["scaleFactor"])
        mesh_output = os.path.abspath(output_mesh_path)

    result["unit"] = "m"
    result["scaledMeshPath"] = mesh_output
    os.makedirs(os.path.dirname(os.path.abspath(output_scale_path)), exist_ok=True)
    with open(output_scale_path, "w", encoding="utf-8") as report_file:
        json.dump(result, report_file, indent=2)
    return result
