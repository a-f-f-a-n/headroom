"""Predeclared GPU trial groups. No remote calls on import."""

import json
import random
import zipfile
from pathlib import Path


def plan(name):
    jobs = {}

    def group(key, policies, seed=42, **kw):
        order = list(policies)
        random.Random(f"{key}-{seed}").shuffle(order)
        for i, p in enumerate(order):
            jobs[f"{key}-{i}"] = dict(policy=p, seed=seed, **kw)

    pair = ["fcfs", "fcfs_instrumented"]
    stock = ["fcfs"]
    adaptive = ["fcfs", "headroom_adaptive_v2"]
    screening = [
        "fcfs",
        "fcfs_instrumented",
        "priority",
        "nested_wait",
        "pascal_phase",
        "headroom_adaptive",
        "headroom_adaptive_v2",
        "elastic_reserve",
    ]
    graded = dict(workload="graded", requests=64, kv_mib=960, interactive=256)
    if name == "v4_transfer":
        comparisons = ["fcfs", "headroom_adaptive_v2", "guarded_v4"]
        group(
            "mixed920",
            comparisons,
            seed=920,
            workload="mixed_lookup",
            requests=18,
            rate=4,
            interactive=256,
            reasoning=2048,
            kv_mib=960,
        )
        group(
            "prefix921",
            comparisons,
            seed=921,
            context=2048,
            workload="shared_prefix",
            requests=24,
            rate=8,
            interactive=256,
            kv_mib=768,
        )
        for seed, model in ((922, "1.7B"), (923, "4B")):
            group(
                f"model{seed}",
                comparisons,
                seed=seed,
                workload="graded_holdout",
                requests=48,
                model=model,
                context=2048,
                rate=6,
                interactive=256,
                kv_mib=768,
            )
        group(
            "pressure924",
            comparisons,
            seed=924,
            workload="graded_holdout",
            requests=96,
            rate=12,
            context=2048,
            interactive=256,
            kv_mib=256,
        )
        group(
            "thinking925",
            ["guarded_v4"] * 2,
            seed=925,
            workload="mixed_lookup",
            requests=18,
            rate=4,
            interactive=256,
            reasoning=2048,
            kv_mib=960,
        )
        jobs["thinking925-1"]["adaptive_thinking"] = True
        return jobs
    if name in ("a100", "l4", "g4"):
        order = ["fcfs", "original", "calibrated"]
        random.Random(1701).shuffle(order)
        for seed in range(1701, 1707):
            small = seed % 2
            for i, variant in enumerate(order):
                job = dict(device=name.upper(), policy="fcfs" if variant == "fcfs" else "guarded_v4_table",
                           model="0.6B" if small else "4B", seed=seed, workload="a100",
                           requests=432, rate=4, interactive=256, kv_mib=960 if small else 4096,
                           async_scheduling=True)
                if variant != "fcfs":
                    job["admission_mode"] = "hard"
                if variant == "calibrated":
                    job["calibrate"] = True
                jobs[f"cap{seed}-{i}"] = job
            order = order[1:] + order[:1]
        return jobs
    if name == "admission":
        modes = ["off", "hard"]
        random.Random(1651).shuffle(modes)
        for seed, workload in [(1651, "azure"), (1652, "burst")]:
            for i, mode in enumerate(modes):
                jobs[f"cap{seed}-{i}"] = dict(
                    seed=seed,
                    policy="guarded_v4_table",
                    admission_mode=mode,
                    workload=workload,
                    requests=24,
                    fixed=True,
                    rate=2,
                    kv_mib=960,
                    async_scheduling=True,
                )
            modes.reverse()  # Counterbalance warm-cache order across workloads.
        return jobs
    if name == "overload":
        variants = ["stock", "original", "deadline"]
        random.Random(1901).shuffle(variants)
        cases = [
            ("sustained", 1080, 4),
            ("sustained", 1080, 4),
            ("sustained", 1080, 4),
            ("graded_holdout", 192, 10),
            ("azure", 24, 2),
            ("burst", 24, 2),
        ]
        for seed, (workload, requests, rate) in enumerate(cases, 1901):
            fixed = workload in ("azure", "burst")
            for index, variant in enumerate(variants):
                job = dict(
                    policy="fcfs" if variant == "stock" else "guarded_v4_table",
                    seed=seed, workload=workload, requests=requests, rate=rate,
                    kv_mib=960, interactive=96 if fixed else 256, async_scheduling=True,
                )
                if fixed:
                    job["fixed"] = True
                if variant != "stock":
                    job["admission_mode"] = "hard"
                if variant == "deadline":
                    job["phase_variant"] = variant
                jobs[f"cap{seed}-{index}"] = job
            variants = variants[1:] + variants[:1]
        return jobs
    if name == "phase_t4":
        for seed in (1801, 1802, 1803):
            variants = ["stock", "original", "profile", "direct", "feedback", "deadline", "tiles", "full"]
            random.Random(seed).shuffle(variants)
            for index, variant in enumerate(variants):
                job = dict(policy="fcfs" if variant == "stock" else "guarded_v4_table",
                           seed=seed, workload="graded_holdout", requests=96, rate=6,
                           kv_mib=960, interactive=256, async_scheduling=True)
                if variant != "stock":
                    job["admission_mode"] = "hard"
                if variant not in ("stock", "original"):
                    job["phase_variant"] = variant
                jobs[f"cap{seed}-{index}"] = job
        return jobs
    if name == "guarded_sustained":
        # Preserve the original shuffled order on seed 1641, then balance
        # position effects by rotating each policy through all three slots.
        trio = list(plan("sustained").values())
        for shift, seed in enumerate((1641, 1642, 1643)):
            for i, spec in enumerate(trio[shift:] + trio[:shift]):
                job = dict(spec, seed=seed)
                if job["policy"] == "guarded_v4_table":
                    job["admission_mode"] = "hard"
                jobs[f"cap{seed}-{i}"] = job
        return jobs
    if name == "sustained":
        group(
            "cap1641",
            ["fcfs_async", "guarded_v4_table", "guarded_v4_table_async"],
            seed=1641,
            workload="sustained",
            requests=1080,
            rate=4,
            kv_mib=960,
            interactive=256,
        )
        for job in jobs.values():
            if job["policy"].endswith("_async"):
                job["policy"] = job["policy"].removesuffix("_async")
                job["async_scheduling"] = True
        return jobs
    if name == "capacity":
        trio = ["fcfs_async", "guarded_v4_table", "guarded_v4_table_async"]
        for seed in (1601, 1602, 1603):
            group(
                f"cap{seed}",
                trio,
                seed=seed,
                workload="capacity",
                requests=384,
                rate=1,
                kv_mib=960,
                interactive=256,
            )
        for seed, mode in [(1611, "azure"), (1612, "burst")]:
            group(
                f"cap{seed}",
                trio,
                seed=seed,
                workload=mode,
                requests=24,
                rate=2,
                kv_mib=960,
                fixed=True,
            )
        for seed, model in [(1621, "1.7B"), (1622, "4B")]:
            group(
                f"cap{seed}",
                trio,
                seed=seed,
                workload="graded_holdout",
                requests=48,
                model=model,
                context=2048,
                rate=6,
                kv_mib=768,
                interactive=256,
            )
        group(
            "cap1631",
            trio,
            seed=1631,
            workload="mixed_lookup",
            requests=18,
            rate=4,
            interactive=256,
            reasoning=2048,
            kv_mib=960,
        )
        for job in jobs.values():
            if job["policy"].endswith("_async"):
                job["policy"] = job["policy"].removesuffix("_async")
                job["async_scheduling"] = True
        return jobs
    if name == "ladder":
        for seed in range(1501, 1506):
            policies = [
                "guarded_v4",
                "guarded_v4_table",
                "guarded_v4_online",
                "guarded_v4_page",
                "guarded_v4_hybrid",
                "headroom_adaptive_v2",
                "headroom_adaptive_v2_async",
            ]
            group(
                f"ladder{seed}",
                policies,
                seed=seed,
                workload="graded_holdout",
                rate=6,
                requests=96,
                interactive=256,
                kv_mib=960,
            )
            if seed == 1501:
                jobs["probe"] = {"repeats": 2}
                group(
                    "control1501",
                    ["fcfs", "fcfs_async", "fcfs_instrumented", "fcfs_instrumented_async"],
                    seed=seed,
                    workload="graded_holdout",
                    rate=6,
                    requests=96,
                    interactive=256,
                    kv_mib=960,
                )
        for job in jobs.values():
            if job.get("policy", "").endswith("_async"):
                job["policy"] = job["policy"].removesuffix("_async")
                job["async_scheduling"] = True
        return jobs
    if name == "slack":
        for seed in range(1201, 1209):
            group(
                f"slack{seed}",
                ["headroom_adaptive_v2", "guarded_v4", "guarded_v4_slack"],
                seed=seed,
                workload="graded_holdout",
                rate=6,
                requests=96,
                interactive=256,
                kv_mib=960,
            )
        return jobs
    if name == "guarded":
        for seed in range(801, 809):
            group(
                f"guard{seed}",
                ["headroom_adaptive_v2", "guarded_v4"],
                seed=seed,
                workload="graded_holdout",
                rate=6,
                requests=96,
                interactive=256,
                kv_mib=960,
            )
        return jobs
    if name == "regression":
        settings = dict(workload="graded_holdout", rate=6, requests=96, interactive=256, kv_mib=960)
        variants = [
            "headroom_adaptive_v2",
            "elastic_reserve",
            "paced_only",
            "adaptive_v3",
            "paced_decode_first",
        ]
        for seed in (510, 711, 712, 713, 714):
            group(f"factor{seed}", variants, seed=seed, **settings)
        for n in (8, 2, 16, 4, 1):
            group(f"limit{n}", ["adaptive_v3"], seed=510, seqs=n, **settings)
        group(
            "alone",
            ["headroom_adaptive_v2"],
            seed=511,
            requests=18,
            rate=4,
            workload="mixed_lookup",
            interactive=256,
            reasoning=2048,
            isolated=True,
            kv_mib=960,
        )
        return jobs
    if name == "paced_remaining":
        return {k: job for k, job in plan("paced").items() if job["seed"] >= 513}
    if name == "paced":
        compare = ["headroom_adaptive_v2", "adaptive_v3"]
        group(
            "parcel",
            compare,
            seed=510,
            workload="graded_holdout",
            rate=6,
            requests=96,
            interactive=256,
            kv_mib=960,
        )
        for seed in range(511, 516):
            group(
                f"mixed{seed}",
                compare,
                seed=seed,
                workload="mixed_lookup",
                rate=4,
                requests=18,
                interactive=256,
                reasoning=2048,
                kv_mib=960,
            )
        return jobs
    if name == "boundary":
        for seed in range(201, 206):
            group(
                f"eval{seed}",
                adaptive,
                seed=seed,
                workload="graded_holdout",
                requests=96,
                rate=6,
                kv_mib=960,
                interactive=256,
            )
        return plan("refine") | jobs
    if name == "followup":
        return plan("length") | plan("overhead")
    if name == "primary":
        return plan("rates") | plan("heldout") | plan("screen")
    if name == "diagnostics":
        return plan("traffic") | plan("profile")
    if name == "sizes":
        return plan("models") | plan("pressure")
    if name == "generalization":
        return plan("models") | plan("traffic") | plan("pressure")
    if name == "controls":
        group("serial", ["fcfs", "fcfs"], seqs=1)
        group("expanded", pair, interactive=256, reasoning=6144)
        group("fixed", pair, interactive=96, reasoning=1536, fixed=True)
    elif name == "length":
        group("longer", pair, context=16384, interactive=256, reasoning=12288)
    elif name == "overhead":
        for seed in range(51, 56):
            group(f"forced{seed}", pair, seed=seed, interactive=96, reasoning=1536, fixed=True)
    elif name == "invariant_first":
        group("invariant", stock * 2, invariant=True)
        group("default", stock * 2)
    elif name == "invariance":
        group("default", stock * 2)
        group("invariant", stock * 2, invariant=True)
    elif name == "refine":
        for r in (4, 6):
            group(f"rate{r}", adaptive, rate=r, **graded)
    elif name == "rates":
        for r in (2, 8, 24, 48):
            group(f"rate{r}", adaptive, rate=r, **graded)
    elif name == "screen":
        group("schedulers", screening, rate=24, **graded)
    elif name == "traffic":
        for mode in ("low_load", "bursty", "shared_prefix", "regime_shift"):
            group(mode, adaptive, workload=mode, requests=12, interactive=256, reasoning=6144)
    elif name == "models":
        for size in ("1.7B", "4B"):
            group(
                size, adaptive, model=size, requests=64, workload="graded", rate=24, interactive=256
            )
    elif name == "profile":
        group(
            "profile",
            ["fcfs_instrumented"],
            profile=True,
            workload="graded",
            requests=16,
            kv_mib=960,
            rate=8,
            interactive=256,
        )
    elif name == "pressure":
        group(
            "natural",
            adaptive,
            model="4B",
            requests=24,
            workload="natural_4b_pressure",
            rate=4,
            interactive=256,
            reasoning=6144,
        )
    elif name == "heldout":
        for seed in range(101, 106):
            group(
                f"eval{seed}",
                adaptive,
                seed=seed,
                workload="graded_holdout",
                requests=96,
                rate=24,
                kv_mib=960,
                interactive=256,
            )
    else:
        raise ValueError(name)
    return jobs


def command(key, params):
    if key == "probe":
        return f"""
result=subprocess.run([sys.executable,'-m','benchmarks.mixed_probe','--output','runs/probe','--repeats','{params["repeats"]}'],cwd="pilot",capture_output=True,text=True)
result.check_returncode()
"""
    args = ["--output", "runs/" + key]
    for k, v in params.items():
        if k == "device":
            continue
        args.append("--" + k.replace("_", "-"))
        if v is not True:
            args.append(str(v))
    return f"""
result=subprocess.run([sys.executable,'-m','benchmarks.pilot']+{args!r},cwd="pilot",capture_output=True,text=True,env=dict(os.environ,VLLM_BATCH_INVARIANT={str(int(params.get("invariant", False)))!r}))
if result.returncode:
    for line in result.stderr.splitlines()[-25:]:
        if 'Error:' in line and not re.search('token|auth|secret|password|https?',line,re.I):
            print(line[:200])
    result.check_returncode()
"""


def matches_device(device, gpu):
    names = ("RTX PRO 6000", "G4") if device == "G4" else (device,)
    return any(name in gpu for name in names)


def verify_campaign(path, jobs, commit):
    controls = {}
    with zipfile.ZipFile(path) as z:
        if z.testzip():
            raise ValueError("Damaged archive")
        for key, params in jobs.items():

            def read(name, key=key):
                return json.loads(z.read(f"{key}/{name}.json"))

            if key == "probe":
                import csv

                from benchmarks.mixed_probe import matrix

                rows = list(csv.DictReader(z.read("probe/mixed.csv").decode().splitlines()))
                shapes = [
                    tuple(int(r[f]) for f in ("target_decoders", "context", "target_prompt"))
                    for r in rows
                ]
                if (
                    shapes != matrix(params["repeats"])
                    or not z.getinfo("probe/trace.jsonl").file_size
                ):
                    raise ValueError("Invalid probe")
                continue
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
            fields = {
                "rate": "arrival_rate_rps",
                "requests": "num_prompts",
                "seqs": "max_num_seqs",
                "context": "max_model_len",
                "interactive": "max_tokens_interactive",
                "reasoning": "max_tokens_reasoning",
                "fixed": "fixed_output_length",
                "isolated": "isolated",
                "seed": "seed",
                "workload": "workload_mode",
            }
            if any(cfg[field] != params[arg] for arg, field in fields.items() if arg in params):
                raise ValueError("Trial settings changed")
            if "admission_mode" in params:
                with z.open(key + "/trace.jsonl") as trace:
                    init = json.loads(trace.readline())
                if any(x.get("admission_mode") != params["admission_mode"] for x in (m, init)):
                    raise ValueError("Wrong admission mode")
                if key.startswith(("cap18", "cap19")):
                    if any(x.get("phase_variant") != params.get("phase_variant") for x in (m, init)):
                        raise ValueError("Unexpected v4 phase variant")
                    if params.get("phase_variant"):
                        with z.open(key + "/trace.jsonl") as trace:
                            if not any(json.loads(line)["event"] == "completion" for line in trace):
                                raise ValueError("Missing completion telemetry")
                if params.get("workload") == "a100":
                    if any(x.get("calibrated_profile") != params.get("calibrate", False) for x in (m, init)):
                        raise ValueError("Unexpected profile")
                    if params.get("calibrate"):
                        from benchmarks.device_profile import fit
                        if fit(z.read(key + "/mixed.csv").decode()) != read("profile"):
                            raise ValueError("Profile mismatch")
            if cfg.get("adaptive_thinking", False) != params.get("adaptive_thinking", False):
                raise ValueError("Unexpected thinking policy")
            if key.startswith(("ladder", "control1501", "cap16", "cap17", "cap18", "cap19")):
                if cfg.pop("async_scheduling") != params.get("async_scheduling", False):
                    raise ValueError("Unexpected overlap mode")
                versions = {r["name"]: r["version"] for r in json.loads(m["packages"])}
                if (
                    not matches_device(params.get("device", "T4"), m["gpu"])
                    or versions["vllm"] != "0.35.0"
                    or versions["transformers"] != "5.25.1"
                    or m["revision"]
                    != json.loads(Path("configs/qwen3_revisions.json").read_text())[cfg["model"]]
                ):
                    raise ValueError("Unexpected runtime")
            if key.startswith("thinking925-"):
                cfg.pop("adaptive_thinking", None)
            if cfg["model"] != "Qwen/Qwen3-" + params.get("model", "0.6B") or cfg[
                "kv_cache_memory_bytes"
            ] != (params.get("kv_mib", 0) * 2**20 or None):
                raise ValueError("Unexpected model or KV capacity")
            if m.get("batch_invariant", "0") != str(int(params.get("invariant", False))):
                raise ValueError("Unexpected batch invariance setting")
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
