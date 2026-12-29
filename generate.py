"""Greedy text completion with a local Wisp export or a Hugging Face model."""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def inference_dtype(device):
    if device == "cpu":
        return torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def load_model(source, device, revision=None):
    tok = AutoTokenizer.from_pretrained(source, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=revision, trust_remote_code=False, use_safetensors=True,
        dtype=inference_dtype(device),
        experts_implementation="eager", attn_implementation="sdpa",
    ).to(device).eval()
    return model, tok


@torch.inference_mode()
def complete(model, tok, prompt, max_new_tokens):
    ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    length = ids.size(1)
    if not length or max_new_tokens < 1:
        raise ValueError("Provide a nonempty prompt and a positive generation length")
    limit = model.config.max_position_embeddings
    if length + max_new_tokens > limit:
        raise ValueError(f"Prompt and generation exceed the {limit}-token context")
    result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            max_new_tokens=max_new_tokens, do_sample=False,
                            use_cache=True, output_router_logits=False)
    return tok.decode(result[0, length:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Export directory or Hugging Face model ID")
    parser.add_argument("--revision", help="Pin the Hub model and tokenizer to the same commit")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    model, tok = load_model(args.model, args.device, args.revision)
    try:
        print(complete(model, tok, args.prompt, args.max_new_tokens))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
