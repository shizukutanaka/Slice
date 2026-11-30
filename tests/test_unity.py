"""Tests for slice.unity (Unity Humanoid bridge, package export, CLI, and C# compile check)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from slice import bitmap, evaluate, pose, smpl, unity
from slice.skeleton import PREDICTED

_DOTNET = shutil.which("dotnet") or (
    str(Path.home() / ".dotnet" / "dotnet")
    if (Path.home() / ".dotnet" / "dotnet").is_file()
    else None
)

_UNITY_STUBS_CS = """\
namespace UnityEngine
{
    public struct HumanLimit { public bool useDefaultValues; }
    public struct HumanBone
    {
        public string boneName;
        public string humanName;
        public HumanLimit limit;
    }
    public struct HumanDescription
    {
        public HumanBone[] human;
        public float upperArmTwist;
        public float lowerArmTwist;
        public float upperLegTwist;
        public float lowerLegTwist;
        public float armStretch;
        public float legStretch;
        public float feetSpacing;
        public bool hasTranslationDoF;
    }
    public static class Debug { public static void Log(object msg) {} }
}
namespace UnityEditor
{
    using UnityEngine;
    public enum ModelImporterAnimationType { None, Legacy, Generic, Human }
    public enum ModelImporterAvatarSetup { NoAvatar, CreateFromThisModel, CopyFromOther }
    public class AssetImporter {}
    public class ModelImporter : AssetImporter
    {
        public ModelImporterAnimationType animationType;
        public ModelImporterAvatarSetup avatarSetup;
        public HumanDescription humanDescription;
    }
    public class AssetPostprocessor
    {
        public string assetPath = "";
        public AssetImporter assetImporter;
    }
}
"""


class TestUnityBridge(unittest.TestCase):
    def test_humanoid_mapping_complete_and_unique(self):
        self.assertEqual(len(unity.SMPL_TO_UNITY_HUMANOID), 22)
        self.assertEqual(
            len(set(unity.SMPL_TO_UNITY_HUMANOID.values())),
            len(unity.SMPL_TO_UNITY_HUMANOID),
        )
        for k in unity.SMPL_TO_UNITY_HUMANOID:
            self.assertIn(k, smpl.SMPL_JOINTS)
        self.assertEqual(
            set(unity.SMPL_TO_UNITY_HUMANOID) | set(unity.UNMAPPED_SMPL_JOINTS),
            set(smpl.SMPL_JOINTS),
        )

    def test_coordinate_conversion(self):
        self.assertEqual(unity.gltf_pos_to_unity((1.0, 2.0, 3.0)), (1.0, 2.0, -3.0))
        self.assertEqual(
            unity.gltf_quat_to_unity((0.1, -0.2, 0.3, 0.9)),
            (-0.1, 0.2, 0.3, 0.9),
        )

    def test_export_unity_package_single_and_animated(self):
        bmp, _ = evaluate.draw_case()
        skel = pose.HeuristicPoseEstimator().estimate(bmp)

        with tempfile.TemporaryDirectory() as d:
            out1 = unity.export_unity_package(skel, os.path.join(d, "single"))
            self.assertFalse(out1["animated"])
            self.assertEqual(out1["state"], PREDICTED)
            self.assertFalse(out1["unity_editor_verified"])
            self.assertTrue(os.path.isfile(out1["glb"]))
            self.assertTrue(os.path.isfile(out1["obj"]))
            self.assertTrue(os.path.isfile(out1["humanoid_json"]))
            self.assertTrue(os.path.isfile(out1["postprocessor_cs"]))
            self.assertTrue(os.path.isfile(out1["readme"]))
            self.assertIsNone(out1["bvh"])

            hdoc = json.loads(Path(out1["humanoid_json"]).read_text(encoding="utf-8"))
            self.assertEqual(len(hdoc["human"]), 22)
            self.assertEqual(len(hdoc["skeleton"]), 24)
            self.assertEqual(hdoc["state"], PREDICTED)
            self.assertFalse(hdoc["unity_editor_verified"])

            out2 = unity.export_unity_package([skel, skel], os.path.join(d, "anim"), fps=24.0)
            self.assertTrue(out2["animated"])
            self.assertTrue(os.path.isfile(out2["bvh"]))
            self.assertTrue(os.path.isfile(out2["bvh_report"]))

    def test_cli_mesh_glb_anim3d_and_unity(self):
        bmp, _ = evaluate.draw_case()
        with tempfile.TemporaryDirectory() as d:
            img1 = os.path.join(d, "f1.png")
            img2 = os.path.join(d, "f2.png")
            raw = bitmap.encode_png(bmp)
            Path(img1).write_bytes(raw)
            Path(img2).write_bytes(raw)

            glb_out = os.path.join(d, "body.glb")
            r1 = subprocess.run(
                [sys.executable, "-m", "slice", "mesh", img1, "--format", "glb", "-o", glb_out],
                capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertTrue(Path(glb_out).read_bytes().startswith(b"glTF"))

            anim_out = os.path.join(d, "motion.glb")
            r2 = subprocess.run(
                [sys.executable, "-m", "slice", "anim3d", img1, img2, "-o", anim_out],
                capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertTrue(Path(anim_out).read_bytes().startswith(b"glTF"))

            u_dir = os.path.join(d, "unity_pkg")
            r3 = subprocess.run(
                [sys.executable, "-m", "slice", "unity", img1, img2, "-o", u_dir],
                capture_output=True, text=True,
            )
            self.assertEqual(r3.returncode, 0, r3.stderr)
            payload = json.loads(r3.stdout)
            self.assertTrue(payload["animated"])
            self.assertTrue(os.path.isfile(payload["postprocessor_cs"]))

    @unittest.skipUnless(_DOTNET, "dotnet SDK not installed")
    def test_postprocessor_cs_compiles_with_dotnet(self):
        with tempfile.TemporaryDirectory() as d:
            proj = Path(d) / "SliceUnityCheck.csproj"
            proj.write_text(
                '<Project Sdk="Microsoft.NET.Sdk">\n'
                "  <PropertyGroup>\n"
                "    <TargetFramework>net8.0</TargetFramework>\n"
                "    <DefineConstants>UNITY_EDITOR</DefineConstants>\n"
                "    <Nullable>disable</Nullable>\n"
                "  </PropertyGroup>\n"
                "</Project>\n",
                encoding="utf-8",
            )
            (Path(d) / "UnityStubs.cs").write_text(_UNITY_STUBS_CS, encoding="utf-8")
            (Path(d) / "SliceHumanoidPostprocessor.cs").write_text(
                unity.generate_postprocessor_cs(), encoding="utf-8"
            )
            proc = subprocess.run(
                [_DOTNET, "build", str(proj), "--nologo", "-v", "quiet"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
