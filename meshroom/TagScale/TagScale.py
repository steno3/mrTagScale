__version__ = "0.1.0"
__author__ = "Nino Rottier"
__license__ = "MPL-2.0"

import os
import sys

from meshroom.core import desc


class TagScale(desc.Node):
    """Estimate metric scale from SfM tag landmarks."""

    __nodeInfo__ = [
        ("method", "Metric scale estimation from multi-view fiducial-tag landmarks."),
        ("methodLicense", "MPL-2.0"),
    ]

    category = "Metrology"
    size = desc.StaticNodeSize(1)

    documentation = """
Estimate the metric scale of an SfM reconstruction from known-size fiducial tags.
The tag corners are read from AliceVision's `.tag16h5.feat` and `.tag16h5.desc`
files in a FeatureExtraction output folder and matched to SfM views by viewId.
Each corner is linked to its 3D SfM landmark through its observation featureId;
the landmark must be observed in at least two views.

The tag side length is the distance between adjacent outer corners, in meters.
FeatureExtraction and SfMData must refer to the same views and use the same
FeatureExtraction results in FeatureMatching and StructureFromMotion.

The node always writes a JSON report with the scale factor (meters per SfM unit).
If an OBJ mesh is connected, it also writes a scaled copy; the source mesh is not
modified.
"""

    inputs = [
        desc.File(
            name="inputSfm",
            label="SfMData",
            description="StructureFromMotion output containing multi-view tag landmarks (.sfm/.json or AliceVision format).",
            value="",
        ),
        desc.File(
            name="featuresFolder",
            label="Features Folder",
            description="FeatureExtraction output folder containing .tag16h5.feat and .tag16h5.desc files.",
            value="",
        ),
        desc.FloatParam(
            name="tagSideLength",
            label="Tag Side Length (m)",
            description="Known distance in meters between adjacent outer tag corners.",
            value=0.1,
            range=(0.000001, 1000000.0, 0.000001),
        ),
        desc.File(
            name="meshPath",
            label="Mesh (OBJ, optional)",
            description="Optional reconstructed OBJ mesh to scale. The input file is never modified.",
            value="",
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug).",
            value="info",
            values=["fatal", "error", "warning", "info", "debug"],
            exclusive=True,
            invalidate=False,
        ),
    ]

    outputs = [
        desc.File(
            name="outputScale",
            label="Scale Report",
            description="JSON report with the estimated meters-per-SfM-unit scale factor.",
            value="{nodeCacheFolder}/metricScale.json",
        ),
        desc.File(
            name="outputMesh",
            label="Scaled Mesh",
            description="Scaled copy of the input OBJ mesh; produced only when Mesh is connected.",
            value="{nodeCacheFolder}/scaledMesh.obj",
        ),
    ]

    @staticmethod
    def importMetricScale():
        moduleName = "_meshroom_tag_scale_metric_scale"
        if moduleName in sys.modules:
            return sys.modules[moduleName]

        sourcePath = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "src", "metric_scale.py")
        )
        if not os.path.isfile(sourcePath):
            raise FileNotFoundError("TagScale processing module not found: {}".format(sourcePath))

        import importlib.util

        spec = importlib.util.spec_from_file_location(moduleName, sourcePath)
        if spec is None or spec.loader is None:
            raise ImportError("Cannot load TagScale processing module: {}".format(sourcePath))

        module = importlib.util.module_from_spec(spec)
        sys.modules[moduleName] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[moduleName]
            raise
        return module

    def processChunk(self, chunk):
        try:
            chunk.logManager.start(chunk.node.verboseLevel.value)
            node = chunk.node
            metricScale = self.importMetricScale()
            result = metricScale.run_metric_scale(
                node.inputSfm.value,
                node.featuresFolder.value,
                node.tagSideLength.value,
                node.outputScale.value,
                mesh_path=node.meshPath.value or None,
                output_mesh_path=node.outputMesh.value if node.meshPath.value else None,
            )
            chunk.logger.info(
                "Estimated metric scale: {:.12g} meters per SfM unit from {} tag edges.".format(
                    result["scaleFactor"], result["measurementCount"]
                )
            )
        finally:
            chunk.logManager.end()
