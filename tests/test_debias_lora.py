import unittest

import torch
import torch.nn as nn

from llm_guardrail.debias_lora import DebiasLayerWrapper, DebiasLoRA


class AddOneLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states + 1.0


class TupleAddOneLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states + 1.0, "past"


def make_identity_lora(scale: float = 2.0) -> DebiasLoRA:
    lora = DebiasLoRA(hidden_dim=2, rank=2)
    with torch.no_grad():
        lora.A.weight.copy_(torch.eye(2))
        lora.B.weight.copy_(scale * torch.eye(2))
    return lora


class DebiasLayerWrapperTest(unittest.TestCase):
    def test_enabled_wrapper_adds_scaled_residual_correction(self):
        wrapper = DebiasLayerWrapper(
            AddOneLayer(),
            make_identity_lora(scale=2.0),
            residual_scale=0.1,
        )
        hidden_states = torch.tensor([[[1.0, 2.0]]])

        output = wrapper(hidden_states)

        expected_original = hidden_states + 1.0
        expected_correction = 0.1 * (2.0 * hidden_states)
        self.assertTrue(torch.allclose(output, expected_original + expected_correction))
        self.assertFalse(torch.allclose(output, 2.0 * hidden_states))

    def test_tuple_outputs_preserve_non_hidden_values(self):
        wrapper = DebiasLayerWrapper(
            TupleAddOneLayer(),
            make_identity_lora(scale=2.0),
            residual_scale=0.1,
        )
        hidden_states = torch.tensor([[[1.0, 2.0]]])

        output = wrapper(hidden_states)

        self.assertIsInstance(output, tuple)
        self.assertEqual(output[1], "past")
        self.assertTrue(torch.allclose(output[0], hidden_states + 1.0 + 0.2 * hidden_states))

    def test_disabled_wrapper_returns_original_layer_output(self):
        wrapper = DebiasLayerWrapper(
            AddOneLayer(),
            make_identity_lora(scale=2.0),
            residual_scale=0.1,
        )
        wrapper.disable_debias()
        hidden_states = torch.tensor([[[1.0, 2.0]]])

        output = wrapper(hidden_states)

        self.assertTrue(torch.allclose(output, hidden_states + 1.0))

    def test_zero_residual_scale_returns_original_layer_output(self):
        wrapper = DebiasLayerWrapper(
            AddOneLayer(),
            make_identity_lora(scale=2.0),
            residual_scale=0.0,
        )
        hidden_states = torch.tensor([[[1.0, 2.0]]])

        output = wrapper(hidden_states)

        self.assertTrue(torch.allclose(output, hidden_states + 1.0))
        self.assertIsNone(wrapper._last_r_hat)


if __name__ == "__main__":
    unittest.main()
