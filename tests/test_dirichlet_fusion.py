import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from checkpoint_utils import load_model_state
from evidential import DirichletFusionHead, dirichlet_statistics, evidential_loss
from model import SegMoTE
from segment_anything.modeling import MaskDecoder, PromptEncoder, TwoWayTransformer


class TinyImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, image):
        embedding = self.scale * image
        return embedding, [embedding]


class FixedCandidateDecoder(nn.Module):
    # Exercise the production routing with one informative expert and three constants.
    forward = MaskDecoder.forward
    num_expert_tokens = 4

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def predict_masks(self, image_embeddings, return_token_scores=False, **kwargs):
        signal = image_embeddings[:, :1] * self.scale
        constant = torch.ones_like(signal)
        masks = torch.cat((signal, 2 * constant, 3 * constant, 4 * constant), dim=1)
        batch_size = signal.shape[0]
        iou = signal.new_tensor([0.99, 0.2, 0.3, 0.8]).expand(batch_size, -1)
        semantic = torch.arange(4, dtype=signal.dtype).view(1, 4, 1).expand(batch_size, 4, 512)
        predictions = (masks, iou, semantic, signal.new_zeros(()), torch.full((batch_size,), 2))
        if return_token_scores:
            scores = signal.new_tensor([2.0, -4.0, 3.0, -0.5]).expand(batch_size, -1)
            return (*predictions, scores)
        return predictions


def make_model(mask_decoder=None, **kwargs):
    real_decoder = mask_decoder is not None
    sam = SimpleNamespace(
        device=torch.device("cpu"),
        image_format="RGB",
        image_encoder=TinyImageEncoder(),
        mask_decoder=mask_decoder if real_decoder else FixedCandidateDecoder(),
        prompt_encoder=PromptEncoder(
            embed_dim=768 if real_decoder else 8,
            image_embedding_size=(2, 2) if real_decoder else (4, 4),
            input_image_size=(8, 8),
            mask_in_chans=4,
        ),
        text_model=nn.Linear(1, 1),
        text_out_dim=nn.Linear(1, 1),
    )
    return SegMoTE(sam, test_mode=True, load_text_tokenizer=False, **kwargs)


def example_inputs():
    image = torch.full((1, 1, 4, 4), -4.0)
    image[..., 2:] = 4.0
    image = torch.cat((image, -image))
    prompt = {
        "point_coords": torch.tensor([[[6.0, 2.0]], [[1.0, 2.0]]]),
        "point_labels": torch.ones(2, 1, dtype=torch.long),
    }
    target = F.interpolate((image > 0).float(), size=(8, 8), mode="nearest")
    return image, prompt, target


class EvidentialTests(unittest.TestCase):
    def test_uniform_dirichlet_and_masked_kl(self):
        target = torch.tensor([[[[0.0, 1.0]]]])
        uniform = torch.ones(1, 2, 1, 2)
        logits, uncertainty, data_uncertainty = dirichlet_statistics(uniform)
        torch.testing.assert_close(logits, torch.zeros_like(target))
        torch.testing.assert_close(uncertainty, torch.ones_like(target))
        torch.testing.assert_close(data_uncertainty, torch.full_like(target, 0.5))
        torch.testing.assert_close(
            evidential_loss(uniform, target, kl_weight=1.0), torch.tensor(1.5)
        )

        correct = torch.tensor([[[[20.0, 1.0]], [[1.0, 20.0]]]])
        torch.testing.assert_close(
            evidential_loss(correct, target, kl_weight=1.0), evidential_loss(correct, target)
        )
        wrong = correct.flip(1)
        kl_penalty = evidential_loss(wrong, target, kl_weight=1.0) - evidential_loss(wrong, target)
        torch.testing.assert_close(kl_penalty, torch.tensor(math.log(20) - 19 / 20))

    def test_extreme_logits_produce_finite_statistics_and_gradients(self):
        head = DirichletFusionHead(num_experts=4)
        experts = torch.tensor(
            [[[[1e4, -1e4]], [[-1e4, 1e4]], [[1e4, 1e4]], [[-1e4, -1e4]]]],
            dtype=torch.float16,
        )
        alpha = head(experts)
        logits, uncertainty, data_uncertainty = dirichlet_statistics(alpha)
        self.assertEqual(alpha.shape, (1, 2, 1, 2))
        self.assertTrue((alpha >= 1).all())
        probability = alpha / alpha.sum(dim=1, keepdim=True)
        torch.testing.assert_close(probability.sum(dim=1), torch.ones_like(probability[:, 0]))
        torch.testing.assert_close(logits.sigmoid(), probability[:, 1:])
        self.assertTrue(((uncertainty > 0) & (uncertainty <= 1)).all())
        self.assertTrue(((data_uncertainty >= 0) & (data_uncertainty <= math.log(2) + 1e-6)).all())
        target = torch.tensor([[[[1.0, 0.0]]]])
        loss = evidential_loss(alpha, target, kl_weight=0.01)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in head.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())


class FusionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_legacy_route_and_interaction(self):
        model = make_model()
        self.assertFalse(any(name.startswith("fusion_head.") for name in model.state_dict()))
        image, prompt, _ = example_inputs()
        outputs, _, moe_idx = model(image, prompt)
        self.assertEqual(set(outputs), {"masks", "low_res_masks", "iou_pred", "semantic_pred"})
        torch.testing.assert_close(moe_idx, torch.full((2,), 2))
        torch.testing.assert_close(outputs["low_res_masks"], torch.full_like(image, 3))
        torch.testing.assert_close(outputs["masks"], torch.full((2, 1, 8, 8), 3.0))
        torch.testing.assert_close(outputs["iou_pred"], torch.full((2, 1), 0.8))
        torch.testing.assert_close(outputs["semantic_pred"], torch.full((2, 1, 512), 3.0))

        image_embedding, intermediate = model.image_forward(image)
        refined, _, _ = model.forward_decoder(image_embedding, prompt, intermediate, inter=True)
        torch.testing.assert_close(refined["low_res_masks"], torch.full_like(image, 4))

    def test_decoder_exposes_all_experts_before_slicing(self):
        image, _, _ = example_inputs()
        decoder = FixedCandidateDecoder()
        decoder_inputs = dict(
            image_embeddings=image,
            image_pe=None,
            sparse_prompt_embeddings=None,
            dense_prompt_embeddings=None,
            text_prompt_embeddings=None,
            interm_embeddings=None,
            inter=False,
            if_prompt=None,
            test_mode=True,
        )
        for multimask in (True, False):
            with self.subTest(multimask=multimask):
                legacy, _, _ = decoder(multimask_output=multimask, **decoder_inputs)
                outputs, _, _ = decoder(
                    multimask_output=multimask, return_expert_logits=True, **decoder_inputs
                )
                self.assertNotIn("expert_logits", legacy)
                expert_logits = outputs["expert_logits"]
                self.assertEqual(expert_logits.shape, (2, 4, 4, 4))
                torch.testing.assert_close(expert_logits[:, :1], image)
                expected_slice = expert_logits[:, 1:] if multimask else expert_logits[:, :1]
                torch.testing.assert_close(legacy["candidate_masks"], expected_slice)

    @torch.no_grad()
    def test_token_dirichlet_uses_last_layer_raw_scores_in_mask_order(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            decoder = MaskDecoder(
                transformer_dim=768,
                transformer=TwoWayTransformer(depth=2, embedding_dim=768, num_heads=8, mlp_dim=32),
                iou_head_hidden_dim=16,
            )
            model = make_model(mask_decoder=decoder, token_fusion="dirichlet").eval()
            image_embedding = torch.randn(2, 768, 2, 2)
            intermediate = torch.randn(2, 2, 2, 768)
        _, prompt, _ = example_inputs()
        first_layer, last_layer = decoder.transformer.layers
        first_layer.w_gate_token.zero_()
        last_layer.w_gate_token.zero_()
        # A token-dependent offset leaves every token's MLP expert and softmax unchanged.
        last_layer.norm2.weight[0] = 0
        last_layer.norm2.bias[0] = 1
        last_layer.w_gate_token[0, 2] = 1
        last_layer.w_gate_token[1, :] = 4

        decoded = []
        capture = decoder.register_forward_hook(lambda _module, _args, result: decoded.append(result[0]))
        with capture, patch.object(
            last_layer, "noisy_top_k_gating_token", wraps=last_layer.noisy_top_k_gating_token,
        ) as gate:
            outputs, _, routed_token = model.forward_decoder(image_embedding, prompt, intermediate, test_mode=True)

        gate.assert_called_once()
        routing_inputs = gate.call_args.args[0]
        scores, mlp_experts = (routing_inputs @ last_layer.w_gate_token).max(dim=-1)
        torch.testing.assert_close(mlp_experts, torch.full((2, 4), 2))
        torch.testing.assert_close(routed_token, scores.argmax(dim=1))
        self.assertTrue((routed_token != 2).any())
        decoder_outputs, = decoded
        torch.testing.assert_close(decoder_outputs["token_scores"], scores)

        alpha = 1 + F.softplus(scores)
        mask_probabilities = decoder_outputs["expert_logits"].sigmoid()
        expected_probability = torch.einsum("be,behw->bhw", alpha, mask_probabilities)
        expected_probability = expected_probability[:, None] / alpha.sum(dim=1)[:, None, None, None]
        torch.testing.assert_close(outputs["low_res_masks"].sigmoid(), expected_probability)

    @torch.no_grad()
    def test_all_token_fusion_modes_match_separate_forwards(self):
        model = make_model().eval()
        image, prompt, _ = example_inputs()
        default, default_loss, default_token = model(image, prompt)
        with patch.object(model.mask_decoder, "predict_masks", wraps=model.mask_decoder.predict_masks) as predict:
            outputs, loss, routed_token = model(image, prompt, return_token_fusion_modes=True)
        predict.assert_called_once()

        modes = ("router", "mean", "dirichlet")
        self.assertEqual(set(outputs["token_fusion_masks"]), set(modes))
        self.assertEqual(set(outputs["token_fusion_low_res_masks"]), set(modes))
        torch.testing.assert_close(loss, default_loss)
        torch.testing.assert_close(routed_token, default_token)
        for key, value in default.items():
            torch.testing.assert_close(outputs[key], value)

        constants = torch.ones_like(image)
        mask_probabilities = torch.cat((image, 2 * constants, 3 * constants, 4 * constants), dim=1).sigmoid()
        torch.testing.assert_close(
            outputs["token_fusion_low_res_masks"]["mean"].sigmoid(), mask_probabilities.mean(dim=1, keepdim=True),
        )
        for mode in modes:
            with self.subTest(mode=mode):
                single = make_model(token_fusion=mode).eval()
                load_model_state(single, model.state_dict())
                separate, _, _ = single(image, prompt)
                torch.testing.assert_close(outputs["token_fusion_masks"][mode], separate["masks"])
                torch.testing.assert_close(outputs["token_fusion_low_res_masks"][mode], separate["low_res_masks"])

    def test_token_fusion_accepts_only_the_base_checkpoint(self):
        legacy = make_model()
        trained_checkpoint = make_model(dirichlet_fusion=True).state_dict()
        for mode in ("mean", "dirichlet"):
            with self.subTest(mode=mode):
                model = make_model(token_fusion=mode)
                self.assertIsNone(model.fusion_head)
                self.assertEqual(model.state_dict().keys(), legacy.state_dict().keys())
                self.assertEqual(dict(model.named_parameters()).keys(), dict(legacy.named_parameters()).keys())
                load_model_state(model, legacy.state_dict())
                with self.assertRaisesRegex(RuntimeError, "fusion_head"):
                    load_model_state(model, trained_checkpoint)

    def test_only_fusion_head_learns_the_signal_in_expert_zero(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = make_model(dirichlet_fusion=True).train()
        image, prompt, target = example_inputs()
        for name in ("image_encoder", "prompt_encoder", "mask_decoder", "text_model", "text_out_dim"):
            self.assertFalse(getattr(model, name).training)
        self.assertTrue(model.fusion_head.training)

        frozen_state = {
            name: value.clone() for name, value in model.state_dict().items()
            if not name.startswith("fusion_head.")
        }
        optimizer = torch.optim.Adam(model.fusion_head.parameters(), lr=0.08)
        initial, _, _ = model(image, prompt)
        initial_loss = evidential_loss(initial["alpha"], target, kl_weight=0.01).item()
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            outputs, _, _ = model(image, prompt)
            evidential_loss(outputs["alpha"], target, kl_weight=0.01).backward()
            optimizer.step()

        for name, parameter in model.named_parameters():
            trainable = name.startswith("fusion_head.")
            self.assertEqual(parameter.requires_grad, trainable, name)
            self.assertEqual(parameter.grad is not None, trainable, name)
        self.assertTrue(any(parameter.grad.abs().sum() > 0 for parameter in model.fusion_head.parameters()))
        for name, value in frozen_state.items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)

        with torch.no_grad():
            outputs, _, _ = model(image, prompt)
            final_loss = evidential_loss(outputs["alpha"], target, kl_weight=0.01).item()
        self.assertLess(final_loss, initial_loss * 0.5)
        torch.testing.assert_close(outputs["masks"] > 0, target.bool())
        self.assertEqual(outputs["low_res_masks"].shape, image.shape)
        alpha = outputs["alpha"]
        torch.testing.assert_close(outputs["masks"].sigmoid(), alpha[:, 1:] / alpha.sum(1, keepdim=True))
        torch.testing.assert_close(outputs["uncertainty"], 2 / alpha.sum(1, keepdim=True))

    def test_real_decoder_and_router_forward_backward(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            decoder = MaskDecoder(
                transformer_dim=768,
                transformer=TwoWayTransformer(depth=1, embedding_dim=768, num_heads=8, mlp_dim=32),
                iou_head_hidden_dim=16,
            )
            model = make_model(mask_decoder=decoder, dirichlet_fusion=True).train()
            image_embedding = torch.randn(2, 768, 2, 2, requires_grad=True)
            intermediate = torch.randn(2, 2, 2, 768, requires_grad=True)
        _, prompt, target = example_inputs()
        outputs, _, moe_idx = model.forward_decoder(image_embedding, prompt, intermediate, test_mode=True)
        self.assertEqual(outputs["alpha"].shape, (2, 2, 8, 8))
        self.assertEqual(moe_idx.shape, (2,))
        loss = evidential_loss(outputs["alpha"], target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNone(image_embedding.grad)
        self.assertIsNone(intermediate.grad)
        self.assertTrue(all(parameter.grad is None for parameter in decoder.parameters()))
        self.assertTrue(any(parameter.grad.abs().sum() > 0 for parameter in model.fusion_head.parameters()))

    def test_legacy_checkpoint_only_initializes_fusion_training(self):
        legacy = make_model().state_dict()
        model = make_model(dirichlet_fusion=True)
        head_before = {name: value.clone() for name, value in model.fusion_head.state_dict().items()}
        with self.assertRaisesRegex(RuntimeError, "fusion_head"):
            load_model_state(model, legacy)
        load_model_state(model, legacy, allow_missing_prefixes=("fusion_head.",))
        for name, value in legacy.items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
        for name, value in head_before.items():
            torch.testing.assert_close(model.fusion_head.state_dict()[name], value, rtol=0, atol=0)


class CheckpointTests(unittest.TestCase):
    def test_clip_prefix_compatibility(self):
        for nested_clip in (True, False):
            with self.subTest(nested_clip=nested_clip):
                model = nn.Module()
                clip = nn.Linear(2, 2, bias=False)
                model.text_model = nn.Module() if nested_clip else clip
                if nested_clip:
                    model.text_model.text_model = clip
                model.mask_decoder = nn.Module()
                model.mask_decoder.expert_tokens = nn.Embedding(4, 2)
                source_clip = "module.text_model." if nested_clip else "module.text_model.text_model."
                state_dict = {
                    source_clip + "weight": torch.full_like(clip.weight, 3),
                    source_clip + "embeddings.position_ids": torch.arange(2).unsqueeze(0),
                    "module.mask_decoder.hq_token.weight": torch.full((4, 2), 5.0),
                }
                load_model_state(model, state_dict)
                torch.testing.assert_close(clip.weight, torch.full((2, 2), 3.0))
                torch.testing.assert_close(model.mask_decoder.expert_tokens.weight, torch.full((4, 2), 5.0))


class ManifestTests(unittest.TestCase):
    def test_training_requires_disjoint_explicit_validation(self):
        from train_fusion import read_manifests

        def sample(name):
            return {"image": f"{name}.png", "label": f"{name}.npz"}

        with TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "Example"
            dataset.mkdir()
            path = dataset / "dataset.json"
            manifest = {
                "labels": {"0": "background", "1": "lesion"},
                "training": [sample("train")],
                "validation": [sample("val")],
                "test": [sample("test")],
            }
            for split in ("training", "validation", "test"):
                for filename in manifest[split][0].values():
                    (dataset / filename).touch()
            path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(len(read_manifests(tmp, ["Example"])), 1)

            for changes in (
                {"validation": []},
                {"validation": [{**sample("val"), "image": "./train.png"}]},
                {"test": [{**sample("test"), "label": "./train.npz"}]},
                {"testing": [{**sample("test"), "image": "./val.png"}]},
            ):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps({**manifest, **changes}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_manifests(tmp, ["Example"])


if __name__ == "__main__":
    unittest.main()
