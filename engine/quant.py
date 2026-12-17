# engine/quant.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class W8A16Linear(nn.Module):
    """Per-Channel Symmetric INT8 Weight-Only Linear (W8A16)"""
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scales", torch.empty((out_features, 1), dtype=torch.bfloat16))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "W8A16Linear":
        layer = cls(linear.in_features, linear.out_features, bias=linear.bias is not None).to(linear.weight.device)
        w = linear.weight.data.float()
        max_val = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
        scale = max_val / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)

        layer.qweight.copy_(q)
        layer.scales.copy_(scale.to(torch.bfloat16))
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.data.to(torch.bfloat16))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scales.to(x.dtype)
        return F.linear(x, w, self.bias)


class W4A16Linear(nn.Module):
    """Group-wise (g=128) Symmetric INT4 Weight-Only Linear with 2-in-1 uint8 bit-packing"""
    def __init__(self, in_features: int, out_features: int, group_size: int = 128, bias: bool = False):
        super().__init__()
        assert in_features % group_size == 0, f"in_features ({in_features}) must be divisible by {group_size}"
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.num_groups = in_features // group_size

        # 每 2 個 4-bit 權重打包成 1 個 uint8，記憶體直接減半再減半 (4x 壓縮)
        self.register_buffer("qweight_packed", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((out_features, self.num_groups, 1), dtype=torch.bfloat16))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "W4A16Linear":
        layer = cls(linear.in_features, linear.out_features, group_size, bias=linear.bias is not None).to(linear.weight.device)
        w = linear.weight.data.float().view(linear.out_features, -1, group_size)
        max_val = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        scale = max_val / 7.0
        # 量化至 [-7, 7]，平移 +8 映射到無號 [1, 15] 以便 4-bit 打包
        q = (torch.round(w / scale).clamp(-7, 7) + 8).to(torch.uint8).view(linear.out_features, -1)

        # Bit-packing: 低 4-bit 放偶數位，高 4-bit 放奇數位
        packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)
        layer.qweight_packed.copy_(packed)
        layer.scales.copy_(scale.to(torch.bfloat16))
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.data.to(torch.bfloat16))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Unpack uint8 -> 兩個 4-bit 權重 -> 減 8 還原 [-7, 7] -> 乘上 group scale
        low = (self.qweight_packed & 0x0F).to(torch.int8) - 8
        high = ((self.qweight_packed >> 4) & 0x0F).to(torch.int8) - 8
        q = torch.stack([low, high], dim=-1).view(self.out_features, self.num_groups, self.group_size)
        w = (q.to(x.dtype) * self.scales.to(x.dtype)).view(self.out_features, self.in_features)
        return F.linear(x, w, self.bias)


def quantize_model(model: nn.Module, mode: str = "w8a16", group_size: int = 128) -> nn.Module:
    """遞迴替換所有 Transformer Linear 層（保留 lm_head 為 BF16 以維持精度）"""
    for name, module in list(model.named_children()):
        if name == "lm_head":
            continue
        if isinstance(module, nn.Linear):
            if mode == "w8a16":
                setattr(model, name, W8A16Linear.from_linear(module))
            elif mode == "w4a16" and module.in_features % group_size == 0:
                setattr(model, name, W4A16Linear.from_linear(module, group_size=group_size))
            elif mode == "w4a16_asym" and module.in_features % group_size == 0:
                setattr(model, name, W4A16AsymLinear.from_linear(module, group_size=group_size))
        else:
            quantize_model(module, mode=mode, group_size=group_size)
    return model


def get_model_weight_gb(model: nn.Module) -> float:
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return total_bytes / (1024 ** 3)


class W4A16AsymLinear(nn.Module):
    """Group-wise Asymmetric INT4 Weight-Only Linear with 2-in-1 uint8 bit-packing"""
    def __init__(self, in_features: int, out_features: int, group_size: int = 128, bias: bool = False):
        super().__init__()
        assert in_features % group_size == 0, f"in_features ({in_features}) must be divisible by {group_size}"
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.num_groups = in_features // group_size

        self.register_buffer("qweight_packed", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((out_features, self.num_groups, 1), dtype=torch.bfloat16))
        self.register_buffer("zeros", torch.empty((out_features, self.num_groups, 1), dtype=torch.bfloat16))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "W4A16AsymLinear":
        layer = cls(linear.in_features, linear.out_features, group_size, bias=linear.bias is not None).to(linear.weight.device)
        w = linear.weight.data.float().view(linear.out_features, -1, group_size)
        min_val = w.amin(dim=-1, keepdim=True)
        max_val = w.amax(dim=-1, keepdim=True)
        scale = (max_val - min_val).clamp(min=1e-5) / 15.0

        # 非對稱量化：完整利用 4-bit 全部 16 個刻度 [0, 15]
        q = torch.round((w - min_val) / scale).clamp(0, 15).to(torch.uint8).view(linear.out_features, -1)
        packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)

        layer.qweight_packed.copy_(packed)
        layer.scales.copy_(scale.to(torch.bfloat16))
        layer.zeros.copy_(min_val.to(torch.bfloat16))
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.data.to(torch.bfloat16))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.qweight_packed & 0x0F
        high = (self.qweight_packed >> 4) & 0x0F
        q = torch.stack([low, high], dim=-1).view(self.out_features, self.num_groups, self.group_size)
        w = (q.to(x.dtype) * self.scales.to(x.dtype) + self.zeros.to(x.dtype)).view(self.out_features, self.in_features)
        return F.linear(x, w, self.bias)