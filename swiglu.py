"""Compute SiLU(gate) * up from a contiguous pair of BF16 projections."""
import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu(x, y, dy, dx, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < WIDTH
    src = row * (2 * WIDTH) + col
    dst = row * WIDTH + col
    gate = tl.load(x + src, mask, 0).to(tl.float32)
    up = tl.load(x + src + WIDTH, mask, 0)
    sigmoid = tl.sigmoid(gate)
    act = (gate * sigmoid).to(tl.bfloat16)
    if dy is None:
        tl.store(y + dst, act * up, mask)
    else:
        grad = tl.load(dy + dst, mask, 0)
        # SiLU'(g) = sigmoid(g) * (1 + g * (1 - sigmoid(g))).
        dg = (grad * up).to(tl.float32) * sigmoid * (1 + gate * (1 - sigmoid))
        tl.store(dx + src, dg, mask)
        tl.store(dx + src + WIDTH, grad * act, mask)


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if (not x.is_cuda or x.ndim != 2 or not x.is_contiguous()
                or x.dtype != torch.bfloat16 or not x.shape[1] or x.shape[1] % 2):
            raise ValueError("Expected a contiguous CUDA BF16 matrix of paired projections")
        rows, width = x.shape[0], x.shape[1] // 2
        ctx.save_for_backward(x)
        y = x.new_empty((rows, width))
        if rows:
            _swiglu[(rows, triton.cdiv(width, 512))](x, y, None, None, width, 512)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        rows, width = grad.shape
        dx = torch.empty_like(x)
        if rows:
            _swiglu[(rows, triton.cdiv(width, 512))](x, None, grad.contiguous(), dx, width, 512)
        return dx
