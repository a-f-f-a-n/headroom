"""Predeclared GPU trial groups. No remote calls on import."""

import json
import random
import zipfile


def plan(name):
    jobs = {}

    def group(key, policies, seed=42, **kw):
        order = list(policies)
        random.Random(f"{key}-{seed}").shuffle(order)
        for i, p in enumerate(order):
            jobs[f"{key}-{i}"] = dict(policy=p, seed=seed, **kw)

    pair = ["fcfs", "fcfs_instrumented"]
    if name == "controls":
        group("serial", ["fcfs", "fcfs"], seqs=1)
        group("expanded", pair, interactive=256, reasoning=6144)
        group("fixed", pair, interactive=96, reasoning=1536, fixed=True)
    else:
        raise ValueError(name)
    return jobs


def command(key, params):
    args = ["--output", "runs/" + key]
    for k, v in params.items():
        args.append("--" + k.replace("_", "-"))
        if v is not True:
            args.append(str(v))
    return f"""
result=subprocess.run([sys.executable,'-m','benchmarks.pilot']+{args!r},cwd='pilot',capture_output=True,text=True)
if result.returncode:
    for line in result.stderr.splitlines()[-25:]:
        if 'Error:' in line and not re.search('token|auth|secret|password|https?',line,re.I):
            print(line[:200])
    result.check_returncode()
"""


def verify_campaign(path, jobs, commit):
    controls = {}
    with zipfile.ZipFile(path) as z:
        if z.testzip():
            raise ValueError("Damaged archive")
        for key, params in jobs.items():

            def read(name, key=key):
                return json.loads(z.read(f"{key}/{name}.json"))

            m = read("manifest")
            cfg = m["config"]
            summary = read("summary")
            samples = read("gpu_samples")
            rows = [json.loads(line) for line in z.read(key + "/records.jsonl").splitlines()]
            if (
                m["commit"] != commit
                or cfg["policy_label"] != params["policy"]
                or len(rows) != cfg["num_prompts"]
                or not samples
                or summary["metrics"]["num_failed"]
                or len(samples) != summary["gpu"]["num_samples"]
                or any(r["metadata"].get("clock_mismatch") for r in rows)
            ):
                raise ValueError(f"Incomplete trial {key}")
            if cfg["scheduler_cls"] and not z.getinfo(key + "/trace.jsonl").file_size:
                raise ValueError("Missing trace")
            ids = {p["request_id"]: p["max_tokens"] for p in m["prompts"]}
            if set(ids) != {r["request_id"] for r in rows} or len(ids) != len(rows):
                raise ValueError("Request mismatch")
            if cfg["fixed_output_length"] and any(
                r["output_tokens"] != ids[r["request_id"]] for r in rows
            ):
                raise ValueError("Unequal fixed work")
            for k in ("policy_label", "output_dir", "scheduler_cls", "trace_path"):
                cfg.pop(k, None)
            ctrl = [m[k] for k in ("config", "prompts", "gpu", "revision", "template", "packages")]
            if controls.setdefault(key.rsplit("-", 1)[0], ctrl) != ctrl:
                raise ValueError("Different controls")
