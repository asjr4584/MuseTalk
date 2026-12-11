"""Exercise actual realtime cache validation with fakes and no model imports."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


def _avatar_method(name, namespace=None):
    repo = Path(__file__).resolve().parents[1]
    tree = ast.parse((repo / "scripts" / "realtime_inference.py").read_text(encoding="utf-8"))
    avatar = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Avatar")
    method = next(n for n in avatar.body if isinstance(n, ast.FunctionDef)
                  and n.name == name)
    namespace = {} if namespace is None else namespace
    exec(compile(ast.Module(body=[method], type_ignores=[]), "realtime_inference.py", "exec"), namespace)
    return namespace[method.name]


class RealtimeMaterialsTest(unittest.TestCase):
    def setUp(self):
        box = (0, 0, 2, 2)
        self.material = SimpleNamespace(
            frame_list_cycle=["frame0", "frame1", "frame1", "frame0"],
            coord_list_cycle=[box, None, None, box],
            input_latent_list_cycle=["latent0", None, None, "latent0"],
            mask_list_cycle=["mask0", "placeholder", "placeholder", "mask0"],
            mask_coords_list_cycle=[box, None, None, box],
        )

    def test_aligned_miss_slots_accepted(self):
        _avatar_method("validate_timeline_material")(self.material)

    def test_compacted_legacy_material_rejected(self):
        self.material.input_latent_list_cycle = ["latent0", "latent0"]
        with self.assertRaisesRegex(ValueError, "timeline cache"):
            _avatar_method("validate_timeline_material")(self.material)

    def test_equal_length_but_wrong_slot_rejected(self):
        self.material.input_latent_list_cycle[1] = "wrong-pose-latent"
        with self.assertRaisesRegex(ValueError, "slot 1"):
            _avatar_method("validate_timeline_material")(self.material)

    def test_directory_source_does_not_contaminate_cached_cycle(self):
        import glob
        import json
        import os
        import pickle

        import cv2
        import numpy as np

        from musetalk.utils.frame_timeline import source_box

        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            cache = root / "cache"
            frames = cache / "full_imgs"
            masks = cache / "mask"
            for folder in (source, frames, masks):
                folder.mkdir(parents=True)
            for name, level in (("take-a.png", 20), ("take-b.png", 80)):
                self.assertTrue(cv2.imwrite(str(source / name),
                                            np.full((16, 16, 3), level, dtype=np.uint8)))
            material = SimpleNamespace(
                video_path=str(source), avatar_path=str(cache), bbox_shift=0, avatar_info={},
                avatar_info_path=cache / "avatar.json", full_imgs_path=frames, mask_out_path=masks,
                coords_path=cache / "coords.pkl", mask_coords_path=cache / "mask_coords.pkl",
                latents_out_path=cache / "latents.pt",
            )
            box = (2, 2, 10, 10)
            deps = dict(
                cv2=cv2, np=np, glob=glob, json=json, os=os, pickle=pickle, tqdm=iter,
                source_box=source_box, TemporaryDirectory=TemporaryDirectory,
                args=SimpleNamespace(version="v1"), fp=None,
                get_landmark_and_bbox=lambda paths, shift: (
                    [box, (0, 0, 0, 0)], [cv2.imread(path) for path in paths]
                ),
                get_image_prepare_material=lambda *_args, **_kwargs: (np.ones((2, 2)), box),
                vae=SimpleNamespace(get_latents_for_unet=lambda _crop: "latent"),
                torch=SimpleNamespace(no_grad=lambda: lambda fn: fn,
                                      save=lambda _latents, path: Path(path).touch()),
            )
            _avatar_method("prepare_material", deps)(material)
            _avatar_method("validate_timeline_material")(material)
            self.assertEqual(sorted(p.name for p in frames.iterdir()),
                             [f"{i:08d}.png" for i in range(4)])
            self.assertEqual([int(cv2.imread(str(frames / f"{i:08d}.png"))[0, 0, 0])
                              for i in range(4)], [20, 80, 80, 20])
            self.assertEqual(sorted(p.name for p in source.iterdir()), ["take-a.png", "take-b.png"])
