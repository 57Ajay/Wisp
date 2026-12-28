"""Same top-k experts and weights, arranged by expert once per layer."""
from types import MethodType

import torch
import torch.nn.functional as F


def routed(self, x, ids, weights):
    """Group [tokens, top_k] assignments, then sum weighted outputs by token."""
    n = len(x)
    # Place all first choices before second choices so order % n recovers each token.
    order = ids.T.contiguous().flatten().argsort(stable=True)
    counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.long)
    counts.scatter_add_(0, ids.flatten(), torch.ones_like(ids.flatten()))
    rows = order % n
    groups = x.index_select(0, rows).split(counts.tolist())
    gate_up = self.gate_up_proj.unbind()
    down = self.down_proj.unbind()
    outputs = []
    for part, w, v in zip(groups, gate_up, down, strict=True):
        pair = F.linear(part, w)
        if pair.is_cuda and pair.dtype == torch.bfloat16:
            from swiglu import SwiGLU
            activated = SwiGLU.apply(pair)
        else:
            gate, up = pair.chunk(2, -1)
            activated = F.silu(gate) * up
        outputs.append(F.linear(activated, v))
    values = torch.cat(outputs) * weights.T.flatten()[order, None]
    return torch.zeros_like(x).index_add_(0, rows, values.to(x.dtype))


def rms(self, x):
    return F.rms_norm(x, self.weight.shape, self.weight, self.variance_epsilon)


def enable(model):
    """Change the forward functions in place and keep Mixtral's parameter names."""
    for layer in model.model.layers:
        experts = layer.mlp.experts
        experts.forward = MethodType(routed, experts)
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            norm.forward = MethodType(rms, norm)
