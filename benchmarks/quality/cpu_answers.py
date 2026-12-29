"""Small CPU-only Qwen3 accuracy controls. Does not estimate vLLM or GPU speed."""

import argparse
import hashlib
import json
import re
import time
import zipfile
from pathlib import Path

from benchmarks.simulation.sweep import write

FILES = {
    "qwen.gguf": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    "gsm.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "long.zip": "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64",
}


def questions(root):
    with (root / "gsm.jsonl").open() as f:
        for i in range(8):
            row = json.loads(next(f))
            yield (
                "gsm",
                i,
                row["question"] + "\nGive just the final number.",
                [row["answer"].split("#### ")[-1].strip()],
            )
    with zipfile.ZipFile(root / "long.zip") as z:
        records = [json.loads(line) for line in z.open("data/multifieldqa_en.jsonl")]
        used = set()
        for i, r in sorted(enumerate(records), key=lambda item: len(item[1]["context"])):
            if r["context"] in used:
                continue
            used.add(r["context"])
            yield (
                "long",
                i,
                r["context"] + "\nAnswer briefly using the document.\n" + r["input"],
                r["answers"],
            )
            if len(used) == 4:
                break


def grade(text, finished, thinking, answers):
    if not finished or (thinking and "</think>" not in text):
        return False, False
    answer = text.split("</think>")[-1].strip()

    def normalize(x):
        return re.sub(r"\s+", " ", x.strip().lower()).replace(",", "").rstrip(".")

    return bool(answer), bool(answer) and normalize(answer) in {normalize(x) for x in answers}


def run(root, tokenizers, mode):
    import llama_cpp as ll
    from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
    from transformers import AutoTokenizer

    for name, expected in FILES.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(name)
    tok = AutoTokenizer.from_pretrained(tokenizers / "0.6B")
    args = {}
    if mode == "kv8":
        args.update(type_k=ll.GGML_TYPE_Q8_0, type_v=ll.GGML_TYPE_Q8_0)
    if mode == "lookup":
        # llama-cpp-python 0.3.38 sizes the score buffer from the explicit flag.
        args["logits_all"] = True
        args["draft_model"] = LlamaPromptLookupDecoding(max_ngram_size=3, num_pred_tokens=3)
    model = ll.Llama(
        model_path=str(root / "qwen.gguf"),
        n_ctx=4096,
        n_threads=3,
        n_threads_batch=3,
        n_gpu_layers=0,
        flash_attn=True,
        verbose=False,
        seed=42,
        **args,
    )
    for task, index, prompt, answers in questions(root):
        thinking = mode == "thinking"
        if thinking and task != "gsm":
            continue
        rendered = tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        ids = tok.encode(rendered, add_special_tokens=False)
        cap = 1024 if thinking else 96
        if len(ids) + cap > 4096:
            raise ValueError("Context overflow")
        model.reset()
        start = time.perf_counter()
        out = model.create_completion(ids, max_tokens=cap, temperature=0, repeat_penalty=1, seed=42)
        seconds = time.perf_counter() - start
        choice = out["choices"][0]
        answer = choice["text"]
        complete, correct = grade(answer, choice["finish_reason"] == "stop", thinking, answers)
        row = dict(
            task=task,
            index=index,
            mode=mode,
            prompt=len(ids),
            output=out["usage"]["completion_tokens"],
            finished=choice["finish_reason"],
            visible=int(complete),
            correct=int(correct),
            text_hash=hashlib.sha256(answer.encode()).hexdigest(),
            seconds=seconds,
        )
        print(task, index, mode, row["output"], int(complete), int(correct), flush=True)
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("tokenizers", type=Path)
    parser.add_argument("mode", choices=("base", "kv8", "lookup", "thinking"))
    args = parser.parse_args()
    write(
        Path(f"experiments/cpu_{args.mode}.csv"), list(run(args.root, args.tokenizers, args.mode))
    )
