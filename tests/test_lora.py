import unittest
from importlib.util import find_spec

import torch
from torch import nn

from sensenova_u1.utils.lora import DynamicLoRALinear, load_and_merge_lora_weight
from sensenova_u1.models.neo_unify.modeling_fm_modules import _linear_compute_dtype


class GGUFLinear(nn.Linear):
    """CPU test double; production detection intentionally uses this class name."""


def _comfy_lora(path: str, down: torch.Tensor, up: torch.Tensor, alpha: float) -> dict:
    prefix = f"diffusion_model.{path}"
    return {
        f"{prefix}.lora_down.weight": down,
        f"{prefix}.lora_up.weight": up,
        f"{prefix}.alpha": torch.tensor(alpha),
    }


class DynamicGGUFLoRATest(unittest.TestCase):
    def test_quantized_storage_dtype_is_not_used_as_compute_dtype(self) -> None:
        module = nn.Module()
        module.weight = nn.Parameter(torch.zeros(2, 2, dtype=torch.uint8), requires_grad=False)
        module.compute_dtype = torch.bfloat16

        self.assertEqual(_linear_compute_dtype(module), torch.bfloat16)

    def test_gguf_lora_adds_runtime_residual_without_modifying_base_weight(self) -> None:
        model = nn.Module()
        model.proj = GGUFLinear(3, 2, bias=False)
        with torch.no_grad():
            model.proj.weight.copy_(torch.tensor([[1.0, 0.0, -1.0], [0.5, 2.0, 0.0]]))
        base_weight = model.proj.weight.detach().clone()
        inputs = torch.tensor([[2.0, -1.0, 0.5]])
        down = torch.tensor([[1.0, 2.0, 0.0], [0.0, -1.0, 1.0]])
        up = torch.tensor([[2.0, 0.0], [0.0, -3.0]])

        load_and_merge_lora_weight(model, _comfy_lora("proj", down, up, alpha=4.0))

        self.assertIsInstance(model.proj, DynamicLoRALinear)
        torch.testing.assert_close(model.proj.weight, base_weight)
        expected = torch.nn.functional.linear(inputs, base_weight)
        expected += torch.nn.functional.linear(torch.nn.functional.linear(inputs, down), up) * 2.0
        torch.testing.assert_close(model.proj(inputs), expected)

    def test_non_comfy_lora_keys_are_supported(self) -> None:
        model = nn.Module()
        model.proj = GGUFLinear(2, 2, bias=False)
        state = {
            "proj.lora_down.weight": torch.eye(2),
            "proj.lora_up.weight": torch.eye(2),
            "proj.alpha": torch.tensor(2.0),
        }

        load_and_merge_lora_weight(model, state)

        self.assertIsInstance(model.proj, DynamicLoRALinear)

    @unittest.skipUnless(find_spec("gguf") and find_spec("diffusers"), "GGUF extra is not installed")
    def test_real_diffusers_gguf_linear_accepts_dynamic_lora(self) -> None:
        import numpy as np
        from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter
        from gguf import GGMLQuantizationType

        model = nn.Module()
        model.proj = GGUFLinear(32, 2, bias=False, compute_dtype=torch.float32)
        # Q8_0 stores each block of 32 values as a float16 scale followed by
        # 32 int8 values. These two all-zero rows represent a 2x32 matrix.
        packed = np.zeros((2, 34), dtype=np.uint8)
        packed[:, :2] = np.frombuffer(np.float16(1.0).tobytes(), dtype=np.uint8)
        model.proj.weight = GGUFParameter(
            torch.from_numpy(packed),
            quant_type=GGMLQuantizationType.Q8_0,
        )
        inputs = torch.arange(32, dtype=torch.float32).unsqueeze(0)
        down = torch.ones(1, 32)
        up = torch.tensor([[2.0], [-3.0]])

        load_and_merge_lora_weight(model, _comfy_lora("proj", down, up, alpha=1.0))

        expected = torch.nn.functional.linear(torch.nn.functional.linear(inputs, down), up)
        torch.testing.assert_close(model.proj(inputs), expected)

    def test_shape_mismatch_fails_before_replacing_target(self) -> None:
        model = nn.Module()
        model.proj = GGUFLinear(3, 2, bias=False)
        original = model.proj
        state = _comfy_lora("proj", torch.ones(2, 4), torch.ones(2, 2), alpha=2.0)

        with self.assertRaisesRegex(ValueError, "LoRA/base shape mismatch"):
            load_and_merge_lora_weight(model, state)

        self.assertIs(model.proj, original)

    def test_multiple_targets_are_installed_atomically(self) -> None:
        model = nn.Module()
        model.first = GGUFLinear(2, 2, bias=False)
        model.second = GGUFLinear(2, 2, bias=False)
        original_first = model.first
        original_second = model.second
        state = {}
        state.update(_comfy_lora("first", torch.eye(2), torch.eye(2), alpha=2.0))
        state.update(_comfy_lora("second", torch.ones(2, 3), torch.eye(2), alpha=2.0))

        with self.assertRaisesRegex(ValueError, "LoRA/base shape mismatch"):
            load_and_merge_lora_weight(model, state)

        self.assertIs(model.first, original_first)
        self.assertIs(model.second, original_second)

    def test_dense_model_keeps_existing_merge_behavior(self) -> None:
        model = nn.Module()
        model.proj = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.proj.weight.zero_()
        down = torch.eye(2)
        up = torch.tensor([[2.0, 0.0], [0.0, 4.0]])

        load_and_merge_lora_weight(model, _comfy_lora("proj", down, up, alpha=2.0))

        self.assertIsInstance(model.proj, nn.Linear)
        torch.testing.assert_close(model.proj.weight, up)


if __name__ == "__main__":
    unittest.main()
