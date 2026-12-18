"""Measure resident SYCL prefill and decode throughput from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import threading

from serve.frontend import effort_kwargs
from serve.server import StrataEngine, engine_args, gguf_frontend


def read_bytes(pid):
    """Linux storage reads charged to the engine, including decode."""
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("docs/qwen4/sycl-b50-resident.json"))
    parser.add_argument("--exe", help="Override the executable from the preset")
    parser.add_argument("--no-xmx", action="store_true", help="Remove --xmx from the preset for comparison")
    parser.add_argument("--prompt", default="Explica en español cómo se forma un arcoíris en unas 60 palabras.")
    parser.add_argument("--max-context", type=int, help="Override the context for this benchmark only")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pad-to", type=int, help="Prepend synthetic context to reach this many input tokens")
    source.add_argument("--document", type=Path, action="append",
                        help="Prepend a UTF-8 document to the question. Repeat to join files with blank lines")
    parser.add_argument("--document-tokens", type=int, help="Use this many document tokens before chat formatting")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--runs", type=int, default=3, help="Timed repetitions after one warm-up")
    options = parser.parse_args()
    if options.tokens < 2 or options.runs < 1:
        parser.error("Choose at least two tokens and one timed repetition")
    if options.document_tokens is not None and (not options.document or options.document_tokens < 1):
        parser.error("--document-tokens requires --document and a positive token count")
    cfg = json.loads(options.config.read_text())
    args = engine_args(cfg)
    if options.max_context is not None:
        if options.max_context < 1:
            parser.error("Choose a positive context length")
        if "--max-context" in args:
            args[args.index("--max-context") + 1] = str(options.max_context)
        else:
            args.extend(["--max-context", str(options.max_context)])
    if options.no_xmx:
        args = [arg for arg in args if arg != "--xmx"]
    tokenizer, template = gguf_frontend(Path(args[args.index("--model") + 1]))

    def render(text):
        prompt = template.render([dict(role="user", content=text)], **effort_kwargs("none"))
        return tokenizer.encode(prompt, parse_special=True)

    if options.document:
        text = "\n\n".join(path.read_text(encoding="utf-8") for path in options.document)
        if options.document_tokens is not None:
            doc = tokenizer.encode(text, parse_special=False)
            if options.document_tokens > len(doc):
                parser.error(f"The document only has {len(doc)} tokens")
            text = tokenizer.decode(doc[:options.document_tokens])
        ids = render(text + "\n" + options.prompt)
        print("input", len(ids), "sha256", hashlib.sha256(json.dumps(ids).encode()).hexdigest(), flush=True)
    else:
        ids = render(options.prompt)
    length = options.pad_to if options.pad_to is not None else len(ids)
    if "--max-context" in args and length + options.tokens - 1 > int(args[args.index("--max-context") + 1]):
        parser.error("Prompt and generation exceed the configured context")
    if options.pad_to is not None:
        extra = options.pad_to - len(ids)
        if extra < 0:
            parser.error(f"The rendered prompt already has {len(ids)} tokens")
        block = tokenizer.encode("La luz del sol se refleja en las gotas de lluvia. " * 32, parse_special=False)
        ids = (block * ((extra + len(block) - 1) // len(block)))[:extra] + ids
    engine = StrataEngine(options.exe or cfg["exe"], args)
    speeds, prompts = [], []

    def generate(inputs):
        stream = engine.generate(inputs, options.tokens, {"temperature": 0}, threading.Event())
        return [token for token in stream if token is not None]

    try:
        if options.document:
            # Warm weights and kernels using only the question.
            generate(render("\n" + options.prompt))
        for i in range(options.runs + 1):
            before = read_bytes(engine.proc.pid) if options.document else None
            output = generate(ids)
            timing = engine.last
            if (len(output) < 2 or timing["decode_ms"] <= 0 or timing.get("reused", 0)
                    or timing["prompt_tokens"] != len(ids) or timing["prompt_ms"] <= 0):
                raise RuntimeError(f"Unusable timing or reused prompt: {timing}")
            speed = (len(output) - 1) * 1000 / timing["decode_ms"]
            if i == 0:
                reference = output
                print("tokens", json.dumps(output), flush=True)
            else:
                if output != reference:
                    raise RuntimeError(f"Greedy tokens differ from the first run on run {i}: {output}")
                speeds.append(speed)
                prompts.append(timing["prompt_ms"])
            if options.document:
                after = read_bytes(engine.proc.pid)
                reads = after - before if before is not None and after is not None else "unavailable"
                prefill = len(ids) * 1000 / timing["prompt_ms"]
                print(i or "first-document", timing, f"decode {speed:.3f} tok/s, prefill {prefill:.3f} tok/s, "
                      f"read_bytes {reads}", flush=True)
            else:
                print(i or "warmup", timing, f"{speed:.3f} tok/s", flush=True)
    finally:
        engine.close()
    prompt_ms = statistics.median(prompts)
    print(f"Median: {statistics.median(speeds):.3f} tok/s, prompt {prompt_ms:.2f} ms, "
          f"prefill {len(ids) * 1000 / prompt_ms:.3f} tok/s")


if __name__ == "__main__":
    main()
