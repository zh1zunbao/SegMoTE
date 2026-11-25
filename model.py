import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataloaders.data_utils import get_points_from_mask, get_bboxes_from_mask
from evidential import DirichletFusionHead, dirichlet_log_odds, dirichlet_statistics
from transformers import AutoTokenizer
import pickle
import re
import random


TOKEN_FUSION_MODES = ("router", "mean", "dirichlet")


class SegMoTE(nn.Module):
    def __init__(
        self,
        sam,
        test_mode=False,
        multimask_output=True,
        category_weights=None,
        select_mask_num=None,
        text_tokenizer_name="openai/clip-vit-base-patch32",
        dirichlet_fusion=False,
        load_text_tokenizer=True,
        token_fusion="router",
        ):
        super().__init__()

        if token_fusion not in TOKEN_FUSION_MODES:
            raise ValueError(f"token_fusion must be one of {TOKEN_FUSION_MODES}, got {token_fusion!r}")
        if dirichlet_fusion and token_fusion != "router":
            raise ValueError("Token fusion and the trained Dirichlet fusion head are mutually exclusive.")

        self.device = sam.device
        self.image_encoder = sam.image_encoder
        self.mask_decoder = sam.mask_decoder
        self.prompt_encoder = sam.prompt_encoder
        self.text_model = sam.text_model
        self.text_out_dim = sam.text_out_dim
        self.tokenizer = AutoTokenizer.from_pretrained(text_tokenizer_name) if load_text_tokenizer else None
        self.test_mode = test_mode
        self.multimask_output = multimask_output
        self.category_weights = category_weights
        self.select_mask_num = select_mask_num
        self.token_fusion = token_fusion

        self.image_format = sam.image_format
        self.image_size = sam.prompt_encoder.input_image_size


        for n, value in self.text_model.named_parameters():
            value.requires_grad = False

        if category_weights is not None:
            self.load_category_weights(category_weights)

        self.fusion_head = None
        if dirichlet_fusion:
            self.requires_grad_(False)
            self.fusion_head = DirichletFusionHead(self.mask_decoder.num_expert_tokens).to(self.device)
            self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.fusion_head is not None:
            for module in self.children():
                if module is not self.fusion_head:
                    module.eval()
        return self

    def image_forward(self, image):
        img_shape = image.shape
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.fusion_head is None):
            image_embedding,interm_embeddings = self.image_encoder(image)
        assert len(image_embedding.shape) == 4, f'required shape is (B, C, H, W), but we get {image_embedding.shape}'

        if self.test_mode or (self.fusion_head is not None and self.select_mask_num is None):
            return_img_embed = image_embedding
            return_interm_embed = interm_embeddings[0].detach().clone()
        else:
            interm_embeddings_repeat = []
            interm_embedding = interm_embeddings[0].detach().clone()

            image_embeddings_repeat = []
            image_embedding = image_embedding.detach().clone()
            for bs in range(img_shape[0]):
                interm_embed = interm_embedding[bs].repeat(self.select_mask_num, 1, 1, 1)
                interm_embeddings_repeat.append(interm_embed)

                image_embed = image_embedding[bs].repeat(self.select_mask_num, 1, 1, 1)
                image_embeddings_repeat.append(image_embed)
            return_interm_embed = torch.cat(interm_embeddings_repeat, dim=0).to(interm_embedding.device)
            return_img_embed = torch.cat(image_embeddings_repeat, dim=0).to(image_embedding.device)


        return return_img_embed,return_interm_embed

    def forward_decoder(
        self, image_embedding, prompt, interm_embeddings, test_mode=False, inter=False, if_prompt=None,
        *, return_token_fusion_modes=False,
    ):
        """Decode once and optionally return mask logits for all three token fusion modes."""
        token_modes = TOKEN_FUSION_MODES if return_token_fusion_modes else (self.token_fusion,)
        needs_token_scores = "dirichlet" in token_modes
        uses_expert_probabilities = needs_token_scores or "mean" in token_modes
        if return_token_fusion_modes and self.fusion_head is not None:
            raise ValueError("Token fusion comparison requires a base SegMoTE model.")
        if inter and needs_token_scores:
            raise ValueError("Dirichlet token fusion requires router scores, which are unavailable with inter=True.")

        if  prompt.get("point_coords", None) is None:
            points = None
        else:
            points = (prompt["point_coords"], prompt["point_labels"])

        fusion_options = {}
        if self.fusion_head is not None or uses_expert_probabilities:
            fusion_options["return_expert_logits"] = True
        if needs_token_scores:
            fusion_options["return_token_scores"] = True
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.fusion_head is None):
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=points,
                boxes=prompt.get("bboxes", None),
                masks=prompt.get("mask_inputs", None),
                text=prompt.get("text_inputs", None),
            )
            outputs, loss, moe_idx = self.mask_decoder(
                image_embeddings=image_embedding,
                image_pe=self.prompt_encoder.get_dense_pe(),
                text_prompt_embeddings=prompt.get("text_inputs", None),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=self.multimask_output,
                interm_embeddings=interm_embeddings,
                inter=inter,
                if_prompt=if_prompt,
                test_mode=True if self.fusion_head is not None else test_mode,
                **fusion_options,
            )

        if self.multimask_output:
            low_res_masks, iou_pred, semantic_pred = self.get_max_pred(outputs,inter)
        else:
            low_res_masks = outputs['candidate_masks'] if inter else outputs['low_res_masks']
            if low_res_masks.ndim == 3:
                low_res_masks = low_res_masks.unsqueeze(1)
            iou_pred, semantic_pred = outputs['iou_pred'], outputs['semantic_pred']

        fusion_outputs = {}
        if self.fusion_head is not None:
            low_res_alpha = self.fusion_head(outputs['expert_logits'])
            alpha = 1.0 + F.interpolate(
                low_res_alpha - 1.0, size=self.image_size, mode='bilinear', align_corners=False,
            )
            low_res_masks = dirichlet_log_odds(low_res_alpha)
            masks, uncertainty, data_uncertainty = dirichlet_statistics(alpha)
            fusion_outputs = {
                'alpha': alpha,
                'uncertainty': uncertainty,
                'data_uncertainty': data_uncertainty,
            }
        elif uses_expert_probabilities:
            low_res_masks_by_mode = {'router': low_res_masks}
            probabilities = outputs['expert_logits'].float().sigmoid()
            eps = torch.finfo(probabilities.dtype).eps
            if "mean" in token_modes:
                low_res_masks_by_mode['mean'] = torch.logit(probabilities.mean(dim=1, keepdim=True), eps=eps)
            if needs_token_scores:
                alpha = 1.0 + F.softplus(outputs['token_scores'].float())
                weights = alpha / alpha.sum(dim=1, keepdim=True)
                fused_probability = (weights[:, :, None, None] * probabilities).sum(dim=1, keepdim=True)
                low_res_masks_by_mode['dirichlet'] = torch.logit(fused_probability, eps=eps)

            masks_by_mode = {
                mode: F.interpolate(
                    low_res_masks_by_mode[mode], size=self.image_size, mode='bilinear', align_corners=False,
                ).float()
                for mode in token_modes
            }
            low_res_masks = low_res_masks_by_mode[self.token_fusion]
            masks = masks_by_mode[self.token_fusion]
            if return_token_fusion_modes:
                fusion_outputs = {
                    'token_fusion_masks': masks_by_mode,
                    'token_fusion_low_res_masks': low_res_masks_by_mode,
                }
        else:
            masks = F.interpolate(low_res_masks, size=self.image_size, mode='bilinear', align_corners=False)

        outputs = {
            'masks': masks.float(),
            'low_res_masks': low_res_masks,
            'iou_pred': iou_pred,
            'semantic_pred': semantic_pred,
            **fusion_outputs,
        }
        return outputs,loss,moe_idx

    def forward(self, image, prompt, *, return_token_fusion_modes=False):
        image_embedding, interm_embeddings = self.image_forward(image)
        fusion_options = {"return_token_fusion_modes": True} if return_token_fusion_modes else {}
        return self.forward_decoder(
            image_embedding,
            prompt,
            interm_embeddings=interm_embeddings,
            test_mode=self.test_mode,
            **fusion_options,
        )

    def supervised_prompts(self, classes, labels, pred_masks, low_res_masks, specify_prompt):
        bs_prompts = {}
        if low_res_masks is not None:
            bs_prompts.update(self.process_mask_prompt(low_res_masks))
        if specify_prompt == 'points':
            bs = labels.shape[0]
            bs_prompts.update(self.process_points_prompt(bs, labels, pred_masks))
        elif specify_prompt == 'text':
            bs_prompts.update(self.process_text_prompt(classes))
        elif specify_prompt == 'bboxes':
            bs = labels.shape[0]
            bs_prompts.update(self.process_bboxes_prompt(bs, labels))

        assert len(bs_prompts)>0, f'prompt error: {bs_prompts}'
        return bs_prompts

    def unsupervised_prompts(self, pseudo_labels, pred_masks, low_res_masks, specify_prompt):
        bs_prompts = {}
        if low_res_masks is not None:
            bs_prompts.update(self.process_mask_prompt(low_res_masks))
        if specify_prompt == 'points':
            bs = pseudo_labels.shape[0]
            bs_prompts.update(self.process_points_prompt(bs, pseudo_labels, pred_masks))

        elif specify_prompt == 'bboxes':
            bs = pseudo_labels.shape[0]
            bs_prompts.update(self.process_bboxes_prompt(bs, pseudo_labels))

        assert len(bs_prompts)>0, f'prompt error: {bs_prompts}'
        return bs_prompts

    def process_text_prompt(self, classes):
        bs_text_prompt = self.text_tokenizer(classes)
        return {'text_inputs': bs_text_prompt.to(self.device)}

    def process_bboxes_prompt(self, bs, labels):
        bs_bboxes = [get_bboxes_from_mask(labels[idx]) for idx in range(bs)]
        return {'bboxes': torch.stack(bs_bboxes, dim=0).to(self.device)}

    def process_points_prompt(self, bs, labels, pred_masks=None):
        if self.test_mode:
            point_num = 1
        else:
            point_num = random.choice([1,3,4,7])

        if pred_masks is not None:
            pred_masks = torch.sigmoid(pred_masks)
            pred_masks = (pred_masks > 0.5).bool().squeeze(1)

        labels = labels.bool().squeeze(1)
        error_area = pred_masks ^ labels

        bs_point_coords = torch.empty((bs, point_num, 2), dtype=torch.long, device=labels.device)
        bs_point_labels = torch.empty((bs, point_num), dtype=torch.long, device=labels.device)

        for idx in range(bs):
            if pred_masks is None:
                point_coords, point_labels = get_points_from_mask(labels[idx], get_point=1)
            else:
                point_coords, point_labels = self.get_points_from_interaction(error_area[idx], pred_masks[idx], labels[idx], get_point=point_num)

            bs_point_coords[idx, :] = torch.as_tensor(point_coords, device=labels.device)
            bs_point_labels[idx, :] = torch.as_tensor(point_labels, device=labels.device)

        return {
            'point_coords': bs_point_coords,
            'point_labels': bs_point_labels
        }

    def process_mask_prompt(self, low_res_masks):
        low_res_masks_logist = low_res_masks.detach().clone()

        return {'mask_inputs': low_res_masks_logist.to(self.device)}

    def text_tokenizer(self, text, tamplate='A segmentation area of a {}.'):
        if self.tokenizer is None:
            raise RuntimeError("Text prompts require load_text_tokenizer=True.")
        norm_text = []
        for t in text:
            t = self.categories_map[t][0]
            t = t.lower().replace('_', ' ').replace("-", " ")
            t = re.sub(r'\s+', ' ', t)
            norm_text.append(t)
        text_list = [tamplate.format(t) for t in norm_text]
        tokens = self.tokenizer(text_list, padding=True, return_tensors="pt")
        for key in tokens.keys():
            tokens[key] = tokens[key].to(self.device)
        text_outputs = self.text_model(**tokens)
        text_embedding = text_outputs.pooler_output
        text_embedding = self.text_out_dim(text_embedding)
        return text_embedding

    def load_category_weights(self, src_weights=None):
        if src_weights is not None:
            with open(src_weights, "rb") as f:
                self.src_weights, self.categories_map, self.category_to_index, self.index_to_category = pickle.load(f)
                self.src_weights = torch.tensor(self.src_weights).to(self.device)

    def category_labels(self, classes):
        norm_target = []
        for clas in classes:
            clas = self.categories_map[clas][1]
            category = clas.lower().replace('_', ' ').replace("-", " ")
            category = category.replace('left','').replace('right', '').strip()
            category = re.sub(r'\s+', ' ', category)
            norm_target.append(category)
        return torch.tensor([self.category_to_index[clas] for clas in norm_target]).unsqueeze(-1).to(self.device)

    def category_loss(self, semantic_preds, classes, ce_loss):
        labels = self.category_labels(classes)
        logits = nn.functional.normalize(semantic_preds, dim=-1) @ self.src_weights
        probs = nn.functional.softmax(logits, dim=-1)
        loss = ce_loss(probs.squeeze(1), labels.squeeze(1))
        return loss, probs

    def get_max_pred(self, outputs,inter):
        low_res_masks = outputs['low_res_masks']
        iou_pred = outputs['iou_pred']
        semantic_pred = outputs['semantic_pred']
        candidate_masks = outputs['candidate_masks']
        max_values, max_indices = torch.max(iou_pred, dim=1, keepdim=True)


        low_res_masks_selected = low_res_masks.unsqueeze(1)
        if inter:
            low_mask_indices = max_indices.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, candidate_masks.shape[2], candidate_masks.shape[3]
            )
            low_res_masks_selected = torch.gather(candidate_masks, 1, low_mask_indices)
        semantic_idices = max_indices.unsqueeze(-1).expand(-1, -1, 512)
        semantic_selected = torch.gather(semantic_pred, 1, semantic_idices)
        return low_res_masks_selected, max_values, semantic_selected

    def get_points_from_interaction(self, error, pr, gt, get_point=1):
        pred, gt = pr.data.cpu().numpy(), gt.data.cpu().numpy()
        error = error.cpu().numpy()
        indices = np.argwhere(error == 1)
        if indices.shape[0] > 0:
            selected_indices = indices[np.random.choice(indices.shape[0], get_point, replace=True)]
        else:
            indices = np.random.randint(0, 256, size=(get_point, 2))
            selected_indices = indices[np.random.choice(indices.shape[0], get_point, replace=True)]

        selected_indices = selected_indices.reshape(-1, 2)
        points, labels = [], []
        for i in selected_indices:
            x, y = i[0], i[1]
            if pred[x,y] == 0 and gt[x,y] == 1:
                label = 1
            elif pred[x,y] == 1 and gt[x,y] == 0:
                label = 0
            else:
                label = -1
            points.append((y, x))
            labels.append(label)
        return np.array(points), np.array(labels)

if __name__ == '__main__':
    print('Test Network')
