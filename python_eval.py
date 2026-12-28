"""Compare greedy Python completions with reference expressions without running them."""
import argparse
import ast
import re
from pathlib import Path

import torch

# Five argument names per task measure sensitivity to spelling.
TASKS = {
    "absolute_value": "abs(x)",
    "negative_of": "-x",
    "square": "x ** 2",
    "cube": "x ** 3",
    "add_one": "x + 1",
    "subtract_one": "x - 1",
    "double": "x * 2",
    "is_positive": "x > 0",
    "is_negative": "x < 0",
    "is_zero": "x == 0",
    "get_length": "len(x)",
    "first_element": "x[0]",
    "last_element": "x[-1]",
    "reverse_string": "x[::-1]",
    "to_uppercase": "x.upper()",
    "to_lowercase": "x.lower()",
    "remove_surrounding_whitespace": "x.strip()",
    "sum_elements": "sum(x)",
    "largest_element": "max(x)",
    "smallest_element": "min(x)",
}


def cases():
    for task, expr in TASKS.items():
        for var in ("x", "a", "value", "item", "input_value"):
            yield f"def {task}({var}):\n    return", re.sub(r"\bx\b", var, expr)


def score(line, reference):
    try:
        tree = ast.parse(line.strip(), mode="eval")
    except (ValueError, SyntaxError, RecursionError):
        return 0, 0
    return 1, int(ast.dump(tree) == ast.dump(ast.parse(reference, mode="eval")))


@torch.inference_mode()
def probes(model, tok):
    model.eval()
    items = list(cases())
    records = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
        for i in range(0, len(items), 20):
            group = items[i:i + 20]
            encoded = [tok.encode(p, add_special_tokens=False) for p, _ in group]
            inputs = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(ids) for ids in encoded], batch_first=True,
                padding_value=tok.pad_token_id, padding_side="left").to(model.device)
            result = model.generate(input_ids=inputs, attention_mask=inputs.ne(tok.pad_token_id).long(),
                                    use_cache=True, max_new_tokens=14, do_sample=False,
                                    pad_token_id=tok.pad_token_id, output_router_logits=False)
            for (prompt, ref), row in zip(group, result[:, inputs.size(1):].tolist()):
                line = tok.decode(row, skip_special_tokens=True).split("\n")[0]
                parsed, matched = score(line, ref)
                records.append(dict(prompt=prompt, line=line, reference=ref, parsed=parsed, matched=matched))
    return dict(total=len(records), parsed=sum(x["parsed"] for x in records),
                matched=sum(x["matched"] for x in records), records=records)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Local Wisp export from export.py")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.export.is_dir():
        parser.error("Expected a local export directory")
    tok = AutoTokenizer.from_pretrained(args.export, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.export, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
        experts_implementation="eager", attn_implementation="sdpa",
    ).to(args.device)
    result = probes(model, tok)
    print(f"Parsed {result['parsed']}/{result['total']} expressions. "
          f"Exact syntax-tree matches {result['matched']}/{result['total']}.")


if __name__ == "__main__":
    main()
