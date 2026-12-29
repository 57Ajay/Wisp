"""Stream text from pinned Parquet files, split by document, and pack token blocks."""
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

SEED = 5717
SMOL = "3ba9d605774198c5868892d7a8deda78031a781f"
MATH = "e92b25a616738fe95dc186b64dfb19f9c8525594"
# config: (repository, revision, file count, fraction in twentieths)
SOURCES = {
    "fineweb-edu-dedup": ("HuggingFaceTB/smollm-corpus", SMOL, 234, 13),
    "cosmopedia-v2": ("HuggingFaceTB/smollm-corpus", SMOL, 104, 5),
    "finemath-4plus": ("HuggingFaceTB/finemath", MATH, 64, 2),
}
SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]
DATA = Path("data")
TOKENIZER = Path("tokenizer")


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(source):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    repo, revision, count, _ = SOURCES[source]
    fs = HfFileSystem(token=False)
    rng = random.Random(f"{SEED}:{source}")
    files = list(range(count))
    rng.shuffle(files)
    for i in files:
        path = f"datasets/{repo}@{revision}/{source}/train-{i:05d}-of-{count:05d}.parquet"
        with fs.open(path, "rb", block_size=32 << 20) as f:
            parquet = pq.ParquetFile(f, pre_buffer=False)
            for batch in parquet.iter_batches(2048, columns=["text"], use_threads=False):
                texts = batch.column(0).to_pylist()
                rng.shuffle(texts)
                yield from texts


def document_id(text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def excluded(text):
    if not text or len(text.strip()) < 100 or len(text) > 250_000:
        return "length"
    if "\x00" in text or "\ufffd" in text or any(t in text for t in SPECIAL):
        return "corrupt_or_special"
    if re.search(r"BEGIN [A-Z ]*PRIVATE KEY|\b(?:AKIA[A-Z0-9]{16}|hf_\w{25,}|ghp_\w{30,})", text):
        return "secret"
    if len(re.findall(r"\S+@\S+\.\w+|\b\d{3}[-. ]\d{3}[-. ]\d{4}\b", text)) >= 3:
        return "contact_list"
    words = text.lower().split()
    if len(words) < 12 or len(set(words)) < len(words) * 0.08 or re.search(r"(.)\1{100}", text):
        return "repetitive"
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if len(set(lines)) * 2 < len(lines):
        return "repetitive"
    return None


def screen(raw):
    reason = excluded(raw)
    return reason, None if reason else document_id(raw)


def screened_rows(source, pool):
    if pool is None:
        for raw in rows(source):
            yield raw, screen(raw)
        return
    from concurrent.futures import ThreadPoolExecutor
    from itertools import batched
    batches = batched(rows(source), 1024)
    with ThreadPoolExecutor(1) as reader:
        pending = reader.submit(next, batches, ())
        while batch := pending.result():
            pending = reader.submit(next, batches, ())
            # Only the parent updates the shared deduplication set, in input order.
            yield from zip(batch, pool.map(screen, batch, chunksize=16), strict=True)


def documents(source, seen, stats, pool=None):
    for raw, (reason, key) in screened_rows(source, pool):
        if reason:
            stats[reason] += 1
            continue
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        validation = int(key[:8], 16) % 32 == 0
        stats["held_out" if validation else "train"] += 1
        yield raw, key, validation


def fit_tokenizer(texts, size=32768):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    bpe = Tokenizer(models.BPE(unk_token=SPECIAL[3]))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=size, special_tokens=SPECIAL, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    bpe.train_from_iterator(texts, trainer=trainer)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe, pad_token=SPECIAL[0], bos_token=SPECIAL[1],
        eos_token=SPECIAL[2], unk_token=SPECIAL[3], model_max_length=1024,
        clean_up_tokenization_spaces=False,
    )
    tok.add_special_tokens({"additional_special_tokens": SPECIAL[4:]})
    if tok.convert_tokens_to_ids(SPECIAL) != list(range(len(SPECIAL))):
        raise ValueError("Special IDs changed")
    for sample in ["café, हिन्दी, 🐈", "  if x:\n\treturn 42  \n", "".join(SPECIAL)]:
        if tok.decode(tok.encode(sample, add_special_tokens=False)) != sample:
            raise ValueError("Tokenizer failed round trip")
    return tok


def train_tokenizer():
    if TOKENIZER.exists():
        raise FileExistsError("Refusing to replace the frozen tokenizer")
    seen = set()
    recipe = {"sources": SOURCES, "seed": SEED, "special_ids": dict(zip(SPECIAL, range(7))),
              "split": "first 32 bits of normalized SHA-256 mod 32 == 0 is held out",
              "bytes": {}, "counts": {}}

    def sample():
        for source, (_, _, _, parts) in SOURCES.items():
            stats = Counter()
            size = 0
            for text, _, validation in documents(source, seen, stats):
                if validation:
                    continue
                yield text
                size += len(text.encode())
                if size >= 10_000_000 * parts:
                    break
            else:
                raise ValueError(f"Insufficient tokenizer data for {source}")
            recipe["bytes"][source] = size
            recipe["counts"][source] = stats
            print(source, size, "bytes", dict(stats), flush=True)

    tok = fit_tokenizer(sample())
    if len(tok) != 32768:
        raise ValueError("Unexpected vocabulary size")
    tmp = Path(".cache/tokenizer-training")
    tmp.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(tmp)
    recipe["sha256"] = sha256(tmp / "tokenizer.json")
    (tmp / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    tmp.rename(TOKENIZER)
    print("Frozen tokenizer:", len(tok), recipe["sha256"])


def load_tokenizer():
    from transformers import AutoTokenizer
    recipe = json.loads((TOKENIZER / "recipe.json").read_text())
    if sha256(TOKENIZER / "tokenizer.json") != recipe["sha256"]:
        raise ValueError("Tokenizer checksum mismatch")
    tok = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True, trust_remote_code=False)
    if tok.convert_tokens_to_ids(SPECIAL) != list(range(7)) or len(tok) != 32768:
        raise ValueError("Tokenizer IDs changed")
    return tok, recipe["sha256"]


def windows(ids, length=1024):
    from itertools import islice
    stream = iter(ids)
    first = next(stream, None)
    while first is not None:
        targets = list(islice(stream, length))
        if len(targets) < length:
            return
        yield [first] + targets
        first = targets[-1]


def source_windows(source, tok, seen, stats, validation, hashes, pool=None):
    from itertools import batched

    def token_ids():
        selected = ((text, key) for text, key, held_out in documents(source, seen, stats, pool)
                    if held_out == validation)
        for batch in batched(selected, 64):
            encoded = tok.backend_tokenizer.encode_batch([x[0] for x in batch], add_special_tokens=False)
            for result, (_, key) in zip(encoded, batch):
                if validation:
                    hashes.append(key)
                yield from result.ids
                yield tok.eos_token_id

    return windows(token_ids())


def mix_order(index, count=16000):
    if count % 20:
        raise ValueError("A full mix needs a multiple of 20 blocks")
    order = [name for name, (_, _, _, parts) in SOURCES.items() for _ in range(parts)] * (count // 20)
    random.Random(SEED + index).shuffle(order)
    return order


def prefix_hash(manifest, count):
    if not 0 <= count <= len(manifest["train"]):
        raise ValueError("Missing training shards")
    prefix = {k: manifest[k] for k in ("tokenizer", "sources", "seed", "validation")}
    prefix["train"] = manifest["train"][:count]
    return hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def write_blocks(name, order, streams):
    import numpy as np
    path = DATA / name
    buffer = np.empty((len(order), 1025), dtype="<u2")
    for i, source in enumerate(order):
        try:
            buffer[i] = next(streams[source])
        except StopIteration as e:
            raise ValueError(f"Exhausted {source}") from e
    digest = hashlib.sha256(buffer).hexdigest()
    if path.exists():
        if sha256(path) != digest:
            raise ValueError(f"Existing shard differs: {path}")
    else:
        tmp = path.with_suffix(".part")
        buffer.tofile(tmp)
        tmp.rename(path)
    return {"file": name, "sha256": digest, "bytes": buffer.nbytes, "blocks": len(order),
            "targets": {s: 1024*n for s, n in Counter(order).items()}}


def pack(shards, pool=None):
    """Replay the prefix on extension, checking old hashes before appending."""
    tok, checksum = load_tokenizer()
    DATA.mkdir(mode=0o700, exist_ok=True)
    manifest = DATA / "manifest.json"
    info = {"tokenizer": checksum, "seed": SEED, "sources": SOURCES, "validation": {}, "train": []}
    seen = set()
    for source in SOURCES:
        stats, hashes = Counter(), []
        stream = source_windows(source, tok, seen, stats, True, hashes, pool)
        entry = write_blocks(f"val-{source}.bin", [source] * 977, {source: stream})
        stream.close()
        entry["hashes"] = hashes
        info["validation"][source] = entry
        print("Validation", source, entry["targets"], dict(stats), flush=True)

    seen = set()
    counts = {s: Counter() for s in SOURCES}
    streams = {s: source_windows(s, tok, seen, counts[s], False, [], pool) for s in SOURCES}
    prior = json.loads(manifest.read_text()) if manifest.exists() else None
    if prior:
        for field in ("tokenizer", "seed", "sources", "validation"):
            if prior[field] != json.loads(json.dumps(info[field])):
                raise ValueError(f"Changed {field}")
    for index in range(shards):
        entry = write_blocks(f"train-{index:05d}.bin", mix_order(index), streams)
        info["train"].append(entry)
        if prior and index < len(prior["train"]):
            if prior["train"][index] != entry:
                raise ValueError("Changed manifest prefix")
        else:
            info["counts"] = counts
            write_json(manifest, info)
        print(entry, flush=True)
    for stream in streams.values():
        stream.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--tokenizer", action="store_true")
    action.add_argument("--shards", type=int, help="total number of immutable 16.384M-target shards")
    parser.add_argument("--parallel", action="store_true", help="Screen rows on eight CPU workers")
    args = parser.parse_args()
    if args.tokenizer:
        train_tokenizer()
    elif args.shards > 0:
        if args.parallel:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context
            with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as pool:
                pack(args.shards, pool)
        else:
            pack(args.shards)
    else:
        parser.error("--shards must be positive")
