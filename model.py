"""Random Mixtral, no pretrained weights. Use the meta device to count without storage."""
from transformers import MixtralConfig, MixtralForCausalLM


def build_model(*, tiny=False, tokenizer=None, experts="eager", fast=False):
    pad, bos, eos = (0, 1, 2) if tokenizer is None else (
        tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id
    )
    config = MixtralConfig(
        vocab_size=64 if tiny else 32768,
        hidden_size=32 if tiny else 1024,
        intermediate_size=64 if tiny else 3584,
        num_hidden_layers=2 if tiny else 16,
        num_attention_heads=4 if tiny else 16,
        num_key_value_heads=2 if tiny else 4,
        head_dim=8 if tiny else 64,
        num_local_experts=4 if tiny else 8,
        num_experts_per_tok=2,
        hidden_act="silu",
        max_position_embeddings=32 if tiny else 1024,
        sliding_window=None,
        tie_word_embeddings=True,
        attention_dropout=0.0,
        rms_norm_eps=1e-5,
        router_aux_loss_coef=0.001,
        router_jitter_noise=0.0,
        output_router_logits=True,
        use_cache=False,
        pad_token_id=pad, bos_token_id=bos, eos_token_id=eos,
        attn_implementation="sdpa", experts_implementation=experts,
    )
    if tokenizer is not None and (len(tokenizer) != config.vocab_size or
                                  None in (pad, bos, eos) or len({pad, bos, eos}) != 3):
        raise ValueError("Tokenizer vocabulary or special IDs do not match")
    model = MixtralForCausalLM(config)
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Embedding and LM head must share one parameter")
    if fast:
        from fast import enable
        enable(model)
    return model


def parameter_counts(model):
    # parameters() counts a shared parameter once. Each expert has equal size.
    total = sum(p.numel() for p in model.parameters())
    expert_params = sum(p.numel() for layer in model.model.layers
                        for p in layer.mlp.experts.parameters())
    cfg = model.config
    active = total - expert_params + expert_params // cfg.num_local_experts * cfg.num_experts_per_tok
    return total, active
