"""Compare complete SYCL and scalar token loops using Tintero's miniature Qwen4."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

import numpy as np
from gguf import GGMLQuantizationType, dequantize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.server import StrataEngine, engine_args
from tools.qwen4_gpu_parity import build_mini_qwen4

ENGINE, *DEVICE = sys.argv[1:]
PROMPT = [1, 7, 3]


def run(model, *flags, prompt=PROMPT, count=4, expect_xmx=None):
    dump = model.parent / "logits.bin"
    dump.unlink(missing_ok=True)
    args = [ENGINE, "--model", str(model), "--tokens", ",".join(map(str, prompt)),
            "--gen", str(count), *flags]
    result = subprocess.run(args, text=True, capture_output=True, timeout=120,
                            env=dict(os.environ, TINTERO_QWEN4_DUMP_LOGITS=str(dump)))
    if result.returncode:
        raise RuntimeError(result.stderr)
    if expect_xmx is not None:
        calls = re.search(r"xmx_attention_calls=(\d+)", result.stderr)
        if not calls or int(calls[1]) != expect_xmx:
            raise AssertionError(f"Unexpected XMX dispatch: {result.stderr}")
        launches = re.search(r"xmx_attention_launches=(\d+)", result.stderr)
        if not launches or not 0 <= int(launches[1]) <= expect_xmx:
            raise AssertionError(f"Unexpected XMX launch count: {result.stderr}")
        if expect_xmx and (int(launches[1]) == 0 or (len(prompt) >= 64 and int(launches[1]) >= expect_xmx)):
            raise AssertionError(f"XMX prompt batching failed: {result.stderr}")
    ids = list(map(int, result.stdout.split("generated:")[1].split()))
    logits = np.fromfile(dump, dtype=np.float32).reshape(count, 128)
    if not np.isfinite(logits).all() or ids != logits.argmax(axis=1).tolist():
        raise AssertionError(f"Bad logits or greedy tokens: {ids}")
    return ids, logits


def unpack_tensors(tensors):
    # Independent decoder from gguf-py. Preserve GGUF dimension order and metadata.
    result = []
    for name, shape, kind, data in tensors:
        if kind == 0:
            result.append((name, shape, kind, data))
            continue
        raw = np.frombuffer(data, dtype=np.uint8).reshape(int(np.prod(shape[1:])), -1)
        values = dequantize(raw, GGMLQuantizationType(kind))
        result.append((name, shape, 0, values.astype("<f4").tobytes()))
    return result


def compare(model, split, oracle):
    expected, ref = run(oracle, "--scalar-reference")
    for path, budget, flags in [(model, "512", []), (split, "1", []), (model, "0", []),
                                (split, "512", ["--preload-experts"])]:
        ids, logits = run(path, *DEVICE, "--cache-mib", budget, *flags)
        error = np.max(np.abs(logits - ref))
        print(path.name, budget, *flags, ids, "max_abs_error", error, flush=True)
        if ids != expected or error > 0.01:
            raise AssertionError(f"Expected {expected}, got {ids}, logit error {error}")
    too_small = subprocess.run([ENGINE, "--model", str(model), *DEVICE, "--tokens", "1",
                                "--cache-mib", "1", "--preload-experts"],
                               capture_output=True, text=True, timeout=30)
    if too_small.returncode != 1 or "Experts exceed" not in too_small.stderr:
        raise AssertionError(f"Expected preload budget failure: {too_small.stderr}")
    return expected


def check_server(model, expected, *, tied=False):
    config = json.loads((ROOT / "docs/qwen4/sycl-b50.json").read_text())
    args = engine_args(config)
    args[args.index("--model") + 1] = str(model)
    args[args.index("--max-context") + 1] = "320"
    engine = StrataEngine(ENGINE, [*args, *DEVICE])
    try:
        if not engine.can_stop or engine.max_context != 320 or engine.info["engine"] != "qwen4-sycl":
            raise AssertionError(engine.info)

        def generate(sampling):
            return [t for t in engine.generate(PROMPT, 4, sampling, threading.Event()) if t is not None]

        if generate({"temperature": 0}) != expected:
            raise AssertionError("Server and CLI tokens differ")
        if tied:
            if generate({"temperature": 0, "presence_penalty": 1.0}) != [0, 2, 4, 5]:
                raise AssertionError("Greedy decoding bypassed the requested penalty")
            return
        sampling = {"temperature": 0.8, "top_k": 8, "seed": 123}
        if generate(sampling) != generate(sampling):
            raise AssertionError("Seeded sampling did not repeat")
        stream = engine.generate(PROMPT, 90, {"temperature": 0}, threading.Event())
        next(t for t in stream if t is not None)
        stream.close()
        if generate({"temperature": 0}) != expected:
            raise AssertionError("Session did not reset after STOP")
    finally:
        engine.close()


def check_attention_growth(directory):
    # Cross multiple KV reallocations and the 128-lane softmax boundary before
    # selecting sparse pools. Compare later positions against the host cache.
    model, _, _ = build_mini_qwen4(directory, idx_top_k=128)
    prompt = [i % 96 + 1 for i in range(129)]
    # Cut the PLE n-gram history inside the first batch and on its last token.
    prompt[17] = prompt[64] = 127
    expected, ref = run(model, "--scalar-reference", prompt=prompt, count=6)
    ids, actual = run(model, *DEVICE, "--preload-experts", prompt=prompt, count=6)
    error = np.max(np.abs(actual - ref))
    print("attention growth", ids, "max_abs_error", error, flush=True)
    if ids != expected or error > 0.01:
        raise AssertionError(f"Attention cache mismatch: expected {expected}, got {ids}, error {error}")


def check_xmx(directory):
    # Two KV heads. Exercise the partial tail, several full tiles, sparse
    # gathering after pool selection, and a group too small for a matrix.
    # One attention layer runs for the prompt and five subsequent tokens.
    # A 16-token budget switches to sparse selection at the fifth pool (20).
    # With 16 heads and budget 256, cover a mixed chunk and a full sparse chunk
    # using eight-head score sharing and indexed XMX value loads.
    for heads, budget, length, calls in ((8, 128, 14, 4), (16, 256, 129, 119),
                                         (8, 16, 24, 14), (8, 64, 130, 120),
                                         (8, 272, 281, 271), (16, 20, 66, 56),
                                         (16, 256, 770, 760), (4, 128, 33, 0)):
        model, _, _ = build_mini_qwen4(directory, attn_heads=heads, idx_top_k=budget,
                                        ctx_len=max(512, length + 5))
        prompt = [i % 96 + 1 for i in range(length)]
        if length == 770:
            # Three full chunks after the first token. Check both the saved
            # history at the first boundary and EOS within a prepared chunk.
            prompt[17] = prompt[256] = prompt[510] = 127
        expected, ref = run(model, "--scalar-reference", prompt=prompt, count=6)
        ids, actual = run(model, "--xmx", "--preload-experts", prompt=prompt, count=6,
                          expect_xmx=calls)
        error = np.max(np.abs(actual - ref))
        print("XMX", heads, budget, length, "max_abs_error", error, flush=True)
        if ids != expected or error > 0.01:
            raise AssertionError(f"XMX mismatch: expected {expected}, got {ids}, error {error}")


def check_greedy_ties(directory):
    # Two reduction tiles, including a partial tile, must agree on the lowest ID.
    def zero_head(tensors):
        return [(name, shape, kind, bytes(len(data)) if name == "output.weight" else data)
                for name, shape, kind, data in tensors]

    model, _, _ = build_mini_qwen4(directory, vocab=1152, transform_tensors=zero_head)
    check_server(model, [0] * 4, tied=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if DEVICE == ["--xmx"]:
            check_xmx(directory)
            return
        for low in (False, True):
            model, split, _ = build_mini_qwen4(directory, extra_quants=not low, low_bit=low)
            oracle_dir = directory / "fp32"
            oracle_dir.mkdir(exist_ok=True)
            oracle, _, _ = build_mini_qwen4(oracle_dir, extra_quants=not low, low_bit=low,
                                            transform_tensors=unpack_tensors)
            expected = compare(model, split, oracle)
            if not low:
                check_server(split, expected)
                # Cross the 16-token sparse attention budget and compare the next five steps.
                prompt = list(range(1, 25))
                reference, logits = run(oracle, "--scalar-reference", prompt=prompt, count=5)
                for flags in ([], ["--preload-experts"]):
                    ids, actual = run(split, *DEVICE, *flags, prompt=prompt, count=5)
                    if ids != reference or np.max(np.abs(actual - logits)) > 0.01:
                        raise AssertionError(f"Long recurrent and sparse attention mismatch {flags}")
            with model.open("r+b") as f:
                f.truncate(model.stat().st_size // 2)
            result = subprocess.run([ENGINE, "--model", str(model), "--tokens", "1", *DEVICE],
                                    capture_output=True, text=True, timeout=30)
            if result.returncode != 1 or "past end of GGUF" not in result.stderr:
                raise AssertionError(f"Truncated model: {result.stderr}")
        check_attention_growth(directory)
        check_greedy_ties(directory)


if __name__ == "__main__":
    main()
