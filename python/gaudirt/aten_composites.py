"""Standard PyTorch PrivateUse1 ATen composite registrations for GaudiRT.

Each composite lowers strictly onto native GaudiRT PrivateUse1 primitives with
zero CPU fallback and exact PyTorch numerical semantics.
"""

import math

import torch


def _gaudirt_linalg_vector_norm(self, ord=2.0, dim=None, keepdim=False, *, dtype=None):
    out_dtype = dtype if dtype is not None else (self.dtype if self.is_floating_point() else torch.float32)
    acc_dtype = torch.float32 if out_dtype in (torch.bfloat16, torch.float16) else out_dtype
    x = self.to(acc_dtype)
    if dim is None or len(dim) == 0:
        dims = list(range(x.ndim))
    else:
        dims = [d % x.ndim for d in dim]
    p = float(ord)
    if p == 2.0:
        res = torch.sqrt(torch.sum(x * x, dim=dims, keepdim=keepdim))
    elif p == 1.0:
        res = torch.sum(torch.abs(x), dim=dims, keepdim=keepdim)
    elif p == float("inf"):
        res = torch.abs(x)
        for d in sorted(dims, reverse=True):
            res = torch.amax(res, dim=d, keepdim=keepdim)
    elif p == float("-inf"):
        res = -torch.abs(x)
        for d in sorted(dims, reverse=True):
            res = torch.amax(res, dim=d, keepdim=keepdim)
        res = -res
    elif p == 0.0:
        res = torch.sum((x != 0).to(acc_dtype), dim=dims, keepdim=keepdim)
    else:
        res = torch.pow(torch.sum(torch.pow(torch.abs(x), p), dim=dims, keepdim=keepdim), 1.0 / p)
    return res.to(out_dtype)


def _gaudirt_linalg_vector_norm_out(self, ord=2.0, dim=None, keepdim=False, *, dtype=None, out):
    res = _gaudirt_linalg_vector_norm(self, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype)
    out.resize_(res.shape)
    out.copy_(res)
    return out


def _gaudirt_var_correction(self, dim=None, *, correction=None, keepdim=False):
    corr = 1.0 if correction is None else float(correction)
    out_dtype = self.dtype if self.is_floating_point() else torch.float32
    acc_dtype = torch.float32 if out_dtype in (torch.bfloat16, torch.float16) else out_dtype
    x = self.to(acc_dtype)
    if x.ndim == 0:
        dims = []
        n = 1
    elif dim is None or len(dim) == 0:
        dims = list(range(x.ndim))
        n = math.prod(x.shape)
    else:
        dims = sorted({int(d) % x.ndim for d in dim})
        n = math.prod(x.shape[d] for d in dims)

    denom = float(n) - corr
    if not dims:
        zero = torch.zeros_like(x)
        return (torch.full_like(zero, float("nan")) if denom <= 0.0 else zero).to(out_dtype)

    mean = torch.mean(x, dim=dims, keepdim=True)
    diff = x - mean
    sq_sum = torch.sum(diff * diff, dim=dims, keepdim=keepdim)
    if denom <= 0.0:
        return torch.full_like(sq_sum, float("nan")).to(out_dtype)
    return (sq_sum / denom).to(out_dtype)


def _gaudirt_var_dim(self, dim, unbiased=True, keepdim=False):
    return _gaudirt_var_correction(
        self, dim=dim, correction=1.0 if unbiased else 0.0, keepdim=keepdim
    )


def _gaudirt_replication_pad1d(self, padding):
    if self.ndim not in (2, 3):
        raise RuntimeError(
            f"GaudiRT: replication_pad1d expects 2D or 3D input, got {self.ndim}D"
        )
    if len(padding) != 2:
        raise RuntimeError(
            f"GaudiRT: replication_pad1d expects 2-element padding, got {len(padding)}"
        )
    pad_l, pad_r = int(padding[0]), int(padding[1])
    length = int(self.shape[-1])
    out_len = length + pad_l + pad_r
    if length <= 0 or out_len < 0 or -pad_l >= length or -pad_r >= length:
        raise RuntimeError(
            f"GaudiRT: invalid replication_pad1d padding ({pad_l}, {pad_r}) for length {length}"
        )

    start = max(0, -pad_l)
    end = length - max(0, -pad_r)
    core = self.narrow(-1, start, end - start) if (start > 0 or end < length) else self

    parts = []
    if pad_l > 0:
        parts.append(self.narrow(-1, 0, 1).expand(*self.shape[:-1], pad_l))
    parts.append(core)
    if pad_r > 0:
        parts.append(self.narrow(-1, length - 1, 1).expand(*self.shape[:-1], pad_r))
    if len(parts) == 1:
        return parts[0].clone()
    return torch.cat(parts, dim=-1)


def _gaudirt_replication_pad1d_out(self, padding, *, out):
    res = _gaudirt_replication_pad1d(self, padding)
    out.resize_(res.shape)
    out.copy_(res)
    return out


def _gaudirt_nan_to_num(self, nan=None, posinf=None, neginf=None):
    if not self.is_floating_point():
        return self.clone()
    finfo = torch.finfo(self.dtype)
    nan_val = 0.0 if nan is None else float(nan)
    pos_val = float(finfo.max) if posinf is None else float(posinf)
    neg_val = float(finfo.min) if neginf is None else float(neginf)

    out = torch.where(torch.isnan(self), torch.full_like(self, nan_val), self)
    is_inf = torch.isinf(self)
    is_posinf = torch.logical_and(is_inf, self > 0)
    is_neginf = torch.logical_and(is_inf, self < 0)
    out = torch.where(is_posinf, torch.full_like(self, pos_val), out)
    out = torch.where(is_neginf, torch.full_like(self, neg_val), out)
    return out


def _gaudirt_nan_to_num_(self, nan=None, posinf=None, neginf=None):
    if not self.is_floating_point():
        return self
    self.copy_(_gaudirt_nan_to_num(self, nan=nan, posinf=posinf, neginf=neginf))
    return self


def _gaudirt_lerp_scalar(self, end, weight):
    out_dtype = torch.promote_types(self.dtype, end.dtype)
    acc_dtype = torch.float32 if out_dtype in (torch.bfloat16, torch.float16) else out_dtype
    a = self.to(acc_dtype)
    b = end.to(acc_dtype)
    return (a + float(weight) * (b - a)).to(out_dtype)


def _gaudirt_lerp_tensor(self, end, weight):
    out_dtype = torch.promote_types(torch.promote_types(self.dtype, end.dtype), weight.dtype)
    acc_dtype = torch.float32 if out_dtype in (torch.bfloat16, torch.float16) else out_dtype
    a = self.to(acc_dtype)
    b = end.to(acc_dtype)
    w = weight.to(acc_dtype)
    return (a + w * (b - a)).to(out_dtype)


def _gaudirt_lerp_scalar_(self, end, weight):
    self.copy_(_gaudirt_lerp_scalar(self, end, weight).to(self.dtype))
    return self


def _gaudirt_lerp_tensor_(self, end, weight):
    self.copy_(_gaudirt_lerp_tensor(self, end, weight).to(self.dtype))
    return self


def _gaudirt_addcmul(self, tensor1, tensor2, *, value=1):
    out_dtype = torch.promote_types(torch.promote_types(self.dtype, tensor1.dtype), tensor2.dtype)
    acc_dtype = torch.float32 if out_dtype in (torch.bfloat16, torch.float16) else out_dtype
    prod = tensor1.to(acc_dtype) * tensor2.to(acc_dtype)
    scale = float(value)
    if scale != 1.0:
        prod = prod * scale
    return (self.to(acc_dtype) + prod).to(out_dtype)


def _gaudirt_addcmul_(self, tensor1, tensor2, *, value=1):
    self.copy_(_gaudirt_addcmul(self, tensor1, tensor2, value=value).to(self.dtype))
    return self


def register_aten_composites():
    """Register standard PrivateUse1 ATen composites once and return the library handle."""
    lib = torch.library.Library("aten", "IMPL")
    lib.impl("linalg_vector_norm", _gaudirt_linalg_vector_norm, "PrivateUse1")
    lib.impl("linalg_vector_norm.out", _gaudirt_linalg_vector_norm_out, "PrivateUse1")
    lib.impl("var.correction", _gaudirt_var_correction, "PrivateUse1")
    lib.impl("var.dim", _gaudirt_var_dim, "PrivateUse1")
    lib.impl("replication_pad1d", _gaudirt_replication_pad1d, "PrivateUse1")
    lib.impl("replication_pad1d.out", _gaudirt_replication_pad1d_out, "PrivateUse1")
    lib.impl("nan_to_num", _gaudirt_nan_to_num, "PrivateUse1")
    lib.impl("nan_to_num_", _gaudirt_nan_to_num_, "PrivateUse1")
    lib.impl("lerp.Scalar", _gaudirt_lerp_scalar, "PrivateUse1")
    lib.impl("lerp.Tensor", _gaudirt_lerp_tensor, "PrivateUse1")
    lib.impl("lerp_.Scalar", _gaudirt_lerp_scalar_, "PrivateUse1")
    lib.impl("lerp_.Tensor", _gaudirt_lerp_tensor_, "PrivateUse1")
    lib.impl("addcmul", _gaudirt_addcmul, "PrivateUse1")
    lib.impl("addcmul_", _gaudirt_addcmul_, "PrivateUse1")
    return lib
