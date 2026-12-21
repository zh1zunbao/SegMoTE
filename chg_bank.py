"""Modality-Aware Causal Head Gating Bank (ModalityCHGBank) for SegMoTE.

Maintains K learnable 200-head causal gate prototypes (144 ViT Encoder + 56 MaskDecoder)
and routes each input image purely from its lightweight pre-Block-0 visual fingerprint
(RGB chromaticity/intensity statistics + frozen patch_embed mean & std) with zero extra
ViT forward pass and zero modality labels required at test time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityCHGBank(nn.Module):
    def __init__(self, num_prototypes: int = 5, enc_depth: int = 12, enc_heads: int = 12,
                 dec_gates: int = 56, patch_dim: int = 768, hidden_dim: int = 64, temp: float = 1.0):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.enc_depth = enc_depth
        self.enc_heads = enc_heads
        self.enc_total = enc_depth * enc_heads
        self.dec_gates = dec_gates
        self.total_gates = self.enc_total + self.dec_gates
        self.temp = temp

        # K x 200 causal gate prototypes, initialized to all ones (identity)
        self.gate_bank = nn.Parameter(torch.ones((num_prototypes, self.total_gates), dtype=torch.float32))

        # Visual fingerprint dimension:
        #   9 image stats (RGB mean[3], RGB std[3], |R-G|, |R-B|, |G-B| mean[3])
        # + 768 patch_embed spatial mean
        # + 768 patch_embed spatial std
        # = 1545
        in_dim = 9 + 2 * patch_dim
        self.router = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_prototypes),
        )

    @torch.no_grad()
    def extract_fingerprint(self, imgs_norm: torch.Tensor, image_encoder: nn.Module) -> torch.Tensor:
        """Compute [B, 1545] visual fingerprint before Block 0 (<0.1ms, frozen patch_embed)."""
        # Image-level color & contrast stats
        rgb_mean = imgs_norm.mean(dim=(2, 3))  # [B, 3]
        rgb_std = imgs_norm.std(dim=(2, 3))    # [B, 3]
        rg = (imgs_norm[:, 0] - imgs_norm[:, 1]).abs().mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        rb = (imgs_norm[:, 0] - imgs_norm[:, 2]).abs().mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        gb = (imgs_norm[:, 1] - imgs_norm[:, 2]).abs().mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        img_stats = torch.cat([rgb_mean, rgb_std, rg, rb, gb], dim=1)  # [B, 9]

        # Frozen ViT patch embedding spatial mean & std
        pe = image_encoder.sam_encoder.patch_embed(imgs_norm)  # [B, 32, 32, 768]
        p_mean = pe.mean(dim=(1, 2))  # [B, 768]
        p_std = pe.std(dim=(1, 2))    # [B, 768]
        return torch.cat([img_stats, p_mean, p_std], dim=1).float()

    def route(self, imgs_norm: torch.Tensor, image_encoder: nn.Module):
        fp = self.extract_fingerprint(imgs_norm, image_encoder)
        logits = self.router(fp)
        weights = F.softmax(logits / float(self.temp), dim=-1)  # [B, K]
        bank_clamped = torch.where((self.gate_bank >= 0) & (self.gate_bank <= 1),
                                   self.gate_bank, self.gate_bank.clamp(0.0, 1.0))
        gates_200 = weights @ bank_clamped  # [B, 200]
        enc_gates = gates_200[:, :self.enc_total].view(-1, self.enc_depth, self.enc_heads)
        dec_gates = gates_200[:, self.enc_total:]
        return enc_gates, dec_gates, logits, weights

    def forward_segmote(
        self,
        model,
        imgs_norm: torch.Tensor,
        prompt: dict,
        *,
        test_mode: bool = True,
        soft_routing_temp=None,
        return_expert_logits: bool = False,
    ):
        enc_gates, dec_gates, router_logits, router_weights = self.route(imgs_norm, model.image_encoder)
        model.image_encoder._external_dynamic_gates = enc_gates
        model.mask_decoder.transformer._external_dynamic_gates = dec_gates
        try:
            img_emb, interm = model.image_forward(imgs_norm)
            outputs, loss, moe_idx = model.forward_decoder(
                img_emb,
                prompt,
                interm_embeddings=interm,
                test_mode=test_mode,
                soft_routing_temp=soft_routing_temp,
                return_expert_logits=return_expert_logits,
            )
        finally:
            model.image_encoder._external_dynamic_gates = None
            model.mask_decoder.transformer._external_dynamic_gates = None
        return outputs, loss, moe_idx, router_logits, router_weights
