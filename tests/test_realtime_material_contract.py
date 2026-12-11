"""Exercise actual realtime cache validation with fakes and no model imports."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


def _validator():
    repo = Path(__file__).resolve().parents[1]
    tree = ast.parse((repo / "scripts" / "realtime_inference.py").read_text(encoding="utf-8"))
    avatar = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Avatar")
    method = next(n for n in avatar.body if isinstance(n, ast.FunctionDef)
                  and n.name == "validate_timeline_material")
    namespace = {}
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
        _validator()(self.material)

    def test_compacted_legacy_material_rejected(self):
        self.material.input_latent_list_cycle = ["latent0", "latent0"]
        with self.assertRaisesRegex(ValueError, "timeline cache"):
            _validator()(self.material)

    def test_equal_length_but_wrong_slot_rejected(self):
        self.material.input_latent_list_cycle[1] = "wrong-pose-latent"
        with self.assertRaisesRegex(ValueError, "slot 1"):
            _validator()(self.material)
