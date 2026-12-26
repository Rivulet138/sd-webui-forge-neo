"""Small CPU-only CLIP compatibility regressions without application startup."""

import unittest

import torch
from transformers import CLIPTextConfig, CLIPTextModel

from backend.nn.clip import IntegratedCLIP


def tiny_config():
    return CLIPTextConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=8, bos_token_id=0, eos_token_id=31, pad_token_id=1)


class LegacyCLIPTextModel(torch.nn.Module):
    """Model double for the nested Transformers 4.x API."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.text_model = CLIPTextModel(config)

    def forward(self, *args, **kwargs):
        return self.text_model(*args, **kwargs)


class CLIPCompatibilityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = tiny_config()
        self.tokens = torch.tensor([[0, 3, 31, 1], [0, 4, 5, 31]])

    def test_legacy_model_is_preserved(self):
        model = IntegratedCLIP(LegacyCLIPTextModel, self.config, add_text_projection=True)
        self.assertIsInstance(model.transformer, LegacyCLIPTextModel)
        self.assertEqual(model.transformer.text_projection.weight.shape, (8, 8))
        self.assertEqual(len(model.transformer(self.tokens, output_hidden_states=True).hidden_states), 3)

    def test_legacy_checkpoint_loads_without_missing_or_duplicate_weights(self):
        reference = CLIPTextModel(self.config).eval()
        core = getattr(reference, "text_model", reference)
        checkpoint = {"transformer.text_model." + key: value.clone() for key, value in core.state_dict().items()}
        checkpoint["transformer.text_projection.weight"] = torch.eye(8) * 2
        checkpoint["logit_scale"] = torch.tensor(4.6055)
        model = IntegratedCLIP(CLIPTextModel, self.config, add_text_projection=True).eval()
        model.load_state_dict(checkpoint, strict=True)
        self.assertEqual(set(model.state_dict()), set(checkpoint))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, checkpoint[key])
        self.assertIs(model.get_submodule("transformer.text_model.encoder.layers.0.self_attn.q_proj"), model.transformer.text_model.encoder.layers[0].self_attn.q_proj)

    def test_forward_preserves_hidden_states_and_pooling(self):
        reference = CLIPTextModel(self.config).eval()
        model = IntegratedCLIP(lambda _: reference, self.config).eval()
        expected = reference(self.tokens, output_hidden_states=True)
        actual = model.transformer(input_ids=self.tokens, output_hidden_states=True)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output)
        self.assertEqual(len(actual.hidden_states), 3)
        for actual_state, expected_state in zip(actual.hidden_states, expected.hidden_states):
            torch.testing.assert_close(actual_state, expected_state)
