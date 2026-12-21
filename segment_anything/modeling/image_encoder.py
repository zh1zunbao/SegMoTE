import timm
from timm.layers import resample_abs_pos_embed_nhwc
import torch
import torch.nn as nn

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        y = self.weight[:, None, None] * x

        x = y + self.bias[:, None, None]
        return x


class ViT(nn.Module):
    def __init__(self,
    encoder_embed_dim: int = 768,
    pretrain_model: str = 'samvit_base_patch16',
    out_chans: int = 256,
    depth: int = 12,
    pretrained: bool = True,
    freeze_encoder: bool = True,
    ) -> None:

        super().__init__()
        self.encoder_embed_dim = encoder_embed_dim
        self.depth = depth
        self.pretrain_model = pretrain_model
        self.sam_encoder = timm.create_model(self.pretrain_model, pretrained=pretrained, num_classes=0)

        if freeze_encoder:
            for name, param in self.sam_encoder.named_parameters():
                param.requires_grad = False

        self.neck = nn.Sequential(
            nn.Conv2d(self.encoder_embed_dim, out_chans, kernel_size=1, bias=False),
            LayerNorm2d(out_chans),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_chans),
        )
        self.register_parameter("encoder_head_gates", None)
        self.encoder_gate_generator = None
        self._encoder_gate_hooks = []
        self._active_dynamic_gates = None
        self._external_dynamic_gates = None

    def enable_head_gates(self, dynamic: bool = False, hidden_dim: int = 32) -> nn.Parameter:
        """Enable 1 head gate per attention head across all ViT blocks (12 x 12 = 144)."""
        num_heads = self.sam_encoder.blocks[0].attn.num_heads
        head_dim = self.sam_encoder.blocks[0].attn.head_dim
        device = self.sam_encoder.patch_embed.proj.weight.device
        dtype = self.sam_encoder.patch_embed.proj.weight.dtype
        if self.encoder_head_gates is None:
            self.encoder_head_gates = nn.Parameter(torch.ones((self.depth, num_heads), device=device, dtype=dtype))
        if dynamic and self.encoder_gate_generator is None:
            gen = nn.Sequential(
                nn.LayerNorm(self.encoder_embed_dim),
                nn.Linear(self.encoder_embed_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.depth * num_heads),
            ).to(device=device, dtype=dtype)
            # Zero-init final layer so training starts identically at encoder_head_gates.
            nn.init.zeros_(gen[-1].weight)
            nn.init.zeros_(gen[-1].bias)
            self.encoder_gate_generator = gen

        if not self._encoder_gate_hooks:
            for layer_idx, block in enumerate(self.sam_encoder.blocks):
                def _make_hook(l_idx: int, n_heads: int, h_dim: int):
                    def _pre_hook(module, inputs):
                        x_in = inputs[0]
                        dyn = self._active_dynamic_gates
                        if dyn is not None:
                            g = dyn[:, l_idx, :]  # [B, num_heads]
                            g = torch.where((g >= 0) & (g <= 1), g, g.clamp(0, 1))
                            bsz = g.shape[0]
                            n_win = x_in.shape[0] // bsz
                            if n_win > 1:
                                g = g.repeat_interleave(n_win, dim=0)
                            scale = g.to(dtype=x_in.dtype, device=x_in.device).repeat_interleave(h_dim, dim=-1).unsqueeze(1)
                        elif self.encoder_head_gates is not None:
                            g = self.encoder_head_gates[l_idx]
                            g = torch.where((g >= 0) & (g <= 1), g, g.clamp(0, 1))
                            scale = g.to(dtype=x_in.dtype, device=x_in.device).repeat_interleave(h_dim).view(1, 1, -1)
                        else:
                            return inputs
                        return (x_in * scale,)
                    return _pre_hook
                handle = block.attn.proj.register_forward_pre_hook(_make_hook(layer_idx, num_heads, head_dim))
                self._encoder_gate_hooks.append(handle)
        return self.encoder_head_gates

    def disable_head_gates(self) -> None:
        """Disable and remove ViT encoder head gates and hooks."""
        for h in self._encoder_gate_hooks:
            h.remove()
        self._encoder_gate_hooks = []
        self.encoder_head_gates = None
        self.encoder_gate_generator = None
        self._active_dynamic_gates = None
        self._external_dynamic_gates = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sam_encoder.patch_embed(x)
        if self.sam_encoder.pos_embed is not None:
            x = x + resample_abs_pos_embed_nhwc(self.sam_encoder.pos_embed, x.shape[1:3])
        x = self.sam_encoder.pos_drop(x)
        x = self.sam_encoder.patch_drop(x)
        x = self.sam_encoder.norm_pre(x)
        if self._external_dynamic_gates is not None:
            self._active_dynamic_gates = self._external_dynamic_gates
        elif self.encoder_gate_generator is not None and self.encoder_head_gates is not None:
            pooled = x.mean(dim=(1, 2))  # [B, C]
            delta = 0.5 * torch.tanh(self.encoder_gate_generator(pooled)).view(
                x.shape[0], self.depth, -1
            )
            self._active_dynamic_gates = self.encoder_head_gates.unsqueeze(0) + delta
        else:
            self._active_dynamic_gates = None
        interm_embeddings = []
        try:
            for i in range(self.depth):
                x = self.sam_encoder.blocks[i](x)
                if i in [2, 5, 8, 11]:
                    interm_embeddings.append(x.clone())
        finally:
            self._active_dynamic_gates = None
        x = self.neck(x.permute(0, 3, 1, 2))

        return x,interm_embeddings

if __name__ == '__main__':
    x = torch.rand((4,3,256,256))
    model = ViT()
    print(model(x).shape)
