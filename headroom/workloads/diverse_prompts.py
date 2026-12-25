"""Deterministic, non-overlapping prompt corpus for zero-prefix-hit & regime-shift benchmarks.

Every long-context passage, reasoning prompt, and interactive prompt is drawn from a
distinct domain and starts with unique opening text so consecutive requests do NOT
share a 64-token prefix block under vLLM prefix caching.
"""

from __future__ import annotations

import random
import re
from typing import Any

_MATH_CUE_RE = re.compile(
    r"\b(calculate|compute|how many|ratio|probability|sum|product|derivative|integral|"
    r"equation|minutes|hours|blocks|percent|median|average|verify|solve|remainder|area|"
    r"volume|speed|distance|cost|profit|permutations|combinations|modulo|prime|divide)\b",
    re.IGNORECASE,
)


def extract_text_prompt_features(prompt_text: str) -> dict[str, int]:
    """Extract lightweight, strictly admission-time lexical features from raw prompt text."""
    words = prompt_text.split()
    digits = sum(1 for ch in prompt_text if ch.isdigit())
    qmarks = prompt_text.count("?")
    has_math = 1 if _MATH_CUE_RE.search(prompt_text) else 0
    return {
        "word_count": len(words),
        "digit_count": digits,
        "question_marks": qmarks,
        "has_math_cue": has_math,
    }


_INTERACTIVE_QUESTIONS: tuple[str, ...] = (
    "Distinguish between cooperative and preemptive multitasking in an operating system kernel in three crisp sentences.",
    "Why does TCP slow start double the congestion window per round trip time rather than adding one packet?",
    "Describe how a write-ahead log preserves durability when a relational database loses power mid-transaction.",
    "State two reasons hash tables degrade toward linear lookup time and one mitigation for each.",
    "What problem does copy-on-write solve during a POSIX fork system call?",
    "Explain why B-trees are preferred over red-black trees for on-disk database indexes.",
    "Summarize the difference between latency-bound and bandwidth-bound GPU kernels in one short paragraph.",
    "How do virtual memory page tables isolate one process address space from another?",
    "Name the three hazards in a classic five-stage RISC instruction pipeline.",
    "Why does LSM-tree compaction trade read amplification for lower random write overhead?",
    "Contrast optimistic concurrency control with strict two-phase locking under low contention.",
    "What is the role of a translation lookaside buffer during virtual-to-physical address translation?",
    "Outline why exponential backoff with jitter prevents synchronized retry storms in network clients.",
    "How does Raft elect a leader without relying on synchronized physical clocks?",
    "Explain what false sharing means when two CPU threads modify adjacent struct fields.",
    "Why do garbage collectors divide objects into young and old generations?",
    "Give one practical advantage and one drawback of bloom filters in storage engines.",
    "How does mmap reduce redundant memory copies when serving static files from disk?",
    "Compare edge-triggered and level-triggered epoll readiness notifications briefly.",
    "Why is tail latency sensitive to queueing utilization above eighty percent?",
    "Summarize how SIMD vector lanes accelerate dense matrix multiplication.",
    "What distinguishes an idempotent HTTP method from a safe HTTP method?",
    "Why does HTTP/3 run over QUIC instead of traditional TCP?",
    "Briefly explain the purpose of memory barriers in lock-free concurrent queues.",
)

_REASONING_PROBLEMS: tuple[str, ...] = (
    "A warehouse packs crates into pallets holding 14 crates each. An order requests 397 crates plus a 5% spare buffer rounded up. How many full pallets and leftover crates are required? Verify each arithmetic step.",
    "Three periodic cron jobs run every 6, 10, and 15 minutes respectively. If all three fire together at 08:15, list every time they fire simultaneously before noon and count how many times total.",
    "Two cyclists start 84 km apart riding toward each other at 16 km/h and 12 km/h. A bee flies between them at 30 km/h until they meet. Calculate both the meeting time and the bee distance, double checking units.",
    "You have 8 identical-looking coins and one counterfeit coin that is slightly heavier. Using a two-pan balance scale, show how to guarantee finding the counterfeit in at most two weighings, covering every outcome branch.",
    "An inference cluster has 160 memory pages. Job Alpha occupies 62 pages and Job Beta occupies 55 pages. Jobs Gamma (24 pages), Delta (19 pages), and Epsilon (14 pages) wait. With a 10% free-page safety margin, determine which subset maximizes admitted jobs without violating the reserve.",
    "Evaluate the expression (29 * 17) - (13^2) + (144 / 9) step by step, then check the result modulo 10 to verify the last digit.",
    "A bookstore marks up novels by 40% above wholesale cost, then runs a 25% clearance discount. Compute the final net percentage profit or loss relative to wholesale cost with a concrete dollar example.",
    "How many distinct 4-letter strings can be formed from the letters of SCHEDULER if no letter is repeated and the string must start with a vowel? Note repeated letters carefully.",
    "A cylindrical water tank of radius 2 m and height 5 m is 60% full. Water drains through a valve at 400 liters per minute. Estimate how many minutes until the tank reaches 10% full (use pi = 3.1416).",
    "Four requests arrive at t=0 with durations 3s, 8s, 2s, and 5s. Compare average turnaround time under FCFS (in arrival order) versus Shortest Job First, showing each completion time.",
    "Find the smallest positive integer N such that N leaves remainder 2 when divided by 3, remainder 3 when divided by 5, and remainder 2 when divided by 7. Verify N against all three divisors.",
    "A fair six-sided die is rolled twice. Calculate the exact probability that the sum is at least 9 given that the first roll is strictly greater than 3. Express as a reduced fraction.",
    "Compare two caching designs: Cache A hits 80% of requests at 1 ms and misses at 45 ms; Cache B hits 92% of requests at 3 ms and misses at 45 ms. Which yields lower expected latency and by how many milliseconds?",
    "If 5 engineers write 5 modules in 5 days working independently, how many days do 10 engineers need to write 30 modules at the same rate? Explain clearly to avoid the classic trap.",
    "A rectangular courtyard measures 18 m by 12 m and is bordered inside by a uniform stone walkway of width 1.5 m. Find the area of the walkway alone using two different methods to confirm.",
    "Solve the linear system 3x + 2y = 29 and 5x - 4y = 19, then substitute both values back into both equations to confirm accuracy.",
    "A commuter train accelerates smoothly from rest to 90 km/h in 25 seconds, cruises for 2 minutes, and decelerates uniformly to rest in 20 seconds. Compute the total distance traveled in kilometers.",
    "Determine whether 2027 is a prime number by testing all prime divisors up to its square root, listing every division remainder you check.",
    "A server processes 120 requests per minute on average. During a microburst, arrival rate triples for 10 seconds while service stays constant. How large is the backlog queue at the end of the burst if it began empty?",
    "Assign priorities to tasks W, X, Y, Z with deadlines (4s, 9s, 6s, 11s) and remaining work (1.5s, 2s, 4s, 5s). Trace Earliest Deadline First versus Least Slack Time First step by step and note any missed deadline.",
    "Convert the decimal integer 469 into both binary and hexadecimal representations, then convert both back to decimal to verify agreement.",
    "A mixture contains 30 liters of 20% saline solution. How many liters of 50% saline solution must be added to reach a 32% saline mixture? Check total salt mass afterward.",
    "A binary min-heap stores 127 distinct keys. What are the exact minimum and maximum possible depths for the second-largest element, and how many leaf nodes exist?",
    "Compute the sum of all integers from 1 to 200 that are divisible by 3 or by 5, making sure not to double-count multiples of 15.",
)

# 32 genuinely distinct domain topics so every long-context passage has completely unique
# vocabulary, sentence structure, and opening tokens (zero shared 64-token prefix blocks).
_DOMAIN_SEEDS: tuple[tuple[str, str], ...] = (
    ("Glaciology", "Alpine glaciers move through a combination of internal plastic deformation under overburden ice weight and basal sliding lubricated by pressurized meltwater channels carved into bedrock."),
    ("Cartography", "Transverse Mercator projections orient the tangent cylinder along a meridian rather than the equator, minimizing scale distortion inside narrow north-south corridors suitable for national topographic grids."),
    ("Metallurgy", "Austenitic stainless steels retain a face-centered cubic crystal lattice at room temperature when alloyed with nickel and chromium, yielding strong corrosion resistance and high ductility after cold working."),
    ("Botany", "Xylem conduits lift dissolved minerals from root hairs to canopy leaves via cohesion-tension forces sustained by stomatal transpiration across sunlit mesophyll cell surfaces."),
    ("Acoustics", "Concert halls control early lateral reflections and reverberation decay time by balancing diffused timber paneling, suspended canopy reflectors, and absorptive upholstery seating layouts."),
    ("Oceanography", "Thermohaline circulation distributes equatorial thermal energy poleward as cooling surface salinity increases water density near high-latitude deep-water formation basins."),
    ("Typography", "Micro-typographic optical sizing widens counter apertures, subtly increases x-height, and loosens letter spacing so small caption glyphs remain legible on low-DPI print stock."),
    ("Aviation", "Winglets attenuate lift-induced drag by interrupting spanwise tip vortices, lowering fuel burn during high-altitude cruise legs where lift coefficient remains elevated."),
    ("Mycology", "Mycorrhizal networks exchange soil phosphorus scavenged by fungal hyphae for photosynthetic carbohydrates exported by woody root cortical cells across forest ecosystems."),
    ("Watchmaking", "Co-axial escapements reduce sliding friction along pallet stone impulse faces, extending mechanical service intervals and improving amplitude stability across positional changes."),
    ("Volcanology", "Explosive silicic eruptions stem from viscous rhyolitic magma trapping exsolving water vapor bubbles until fragmentation triggers supersonic ash-and-pumice plumes."),
    ("Archaeology", "Stratigraphic excavation records artifact provenance within discrete depositional horizons, separating undisturbed cultural layers from intrusive pits or erosional fill."),
    ("Ceramics", "Porcelain vitrifies near thirteen hundred Celsius as feldspar flux dissolves silica and mullite needles interlock within kaolin clay bodies to eliminate open porosity."),
    ("Optics", "Achromatic doublets pair crown glass positive lenses with flint glass negative elements to cancel chromatic focal shift across blue and red visible wavelengths."),
    ("Entomology", "Honeybee waggle dances encode solar-relative azimuth through run orientation on vertical comb while waggle duration correlates with perceived foraging flight distance."),
    ("Hydrology", "Unit hydrographs model watershed stormwater runoff response to a uniform pulse of excess rainfall, capturing basin lag time, peak discharge, and recession slope."),
    ("Paleontology", "Taphonomic bias filters fossil assemblages toward mineralized skeletal elements deposited rapidly inside anoxic fluvial or marine sediments before scavenger disruption."),
    ("Astronomy", "Transit photometry detects exoplanets via periodic fractional dips in host stellar flux, constraining orbital period and planet-to-star radius ratio during aligned syzygies."),
    ("Textiles", "Twill weaves step weft floats diagonally across warp ends to raise tear resistance, improve drape flexibility, and hide surface abrasion better than plain weaves."),
    ("Seismology", "Shear waves cannot propagate through liquid outer core iron alloys, producing classic seismic shadow zones beyond one hundred four degrees from an earthquake epicenter."),
    ("Agronomy", "No-till cover cropping preserves soil aggregate structure, boosts organic carbon retention, reduces wind erosion, and moderates root-zone moisture swings across dry spells."),
    ("Linguistics", "Agglutinative morphologies stack discrete invariable affixes onto verbal stems so grammatical tense, case, evidentiality, and person remain transparently segmentable."),
    ("Fermentation", "Sourdough starters balance heterofermentative lactobacilli producing lactic and acetic acids alongside acid-tolerant wild yeasts generating carbon dioxide crumb expansion."),
    ("Geodesy", "Satellite laser ranging bounces picosecond optical pulses off retroreflector arrays to measure crustal plate drift, tidal flexing, and polar wobble to millimeter precision."),
    ("Navigation", "Celestial sight reduction compares observed sextant altitude against tabulated Greenwich hour angle and declination to draw intersecting Sumner lines of position."),
    ("Railways", "Cant deficiency on banked rail curves caps passenger cornering speed before lateral flange wear and occupant discomfort exceed civil engineering comfort thresholds."),
    ("Glassblowing", "Annealing ovens cool blown borosilicate vessels gradually through the strain point to relieve residual thermal stresses that would otherwise trigger spontaneous fracture."),
    ("Meteorology", "Rossby waves meander along mid-latitude jet streams due to conservation of potential vorticity as air parcels traverse shifting planetary Coriolis latitude gradients."),
    ("Bridge Engineering", "Cable-stayed spans transmit roadway dead loads directly into tall concrete pylons via diagonal tension stays, avoiding the massive end anchorages required by suspension bridges."),
    ("Microbiology", "Biofilm matrices encase sessile bacterial colonies within extracellular polymeric substances that retard antibiotic diffusion and promote horizontal gene exchange."),
    ("Mineralogy", "Feldspar solid solutions span potassium, sodium, and calcium end-members whose exsolution lamellae crystallize into iridescent perthite textures under slow plutonic cooling."),
    ("Urban Forestry", "Street tree canopies cool pedestrian pavements through evapotranspiration and albedo shading while intercepting fine particulate matter and attenuating peak stormwater runoff."),
)

_ANALYSIS_ANGLES: tuple[str, ...] = (
    "From an empirical measurement standpoint, observers calibrate instruments against reference standards, track seasonal drift, quantify sampling uncertainty, and cross-check anomalies across independent field sites.",
    "Energy conservation governs rate limits inside this system: driving gradients establish flux magnitudes while dissipative resistance determines steady-state equilibrium and transient recovery constants.",
    "Spatial heterogeneity produces sharp local transitions where boundary conditions shift abruptly, forcing planners to pair coarse regional models with high-resolution localized surveys.",
    "Historical records demonstrate that incremental refinements to instrumentation frequently uncover secondary feedback loops previously masked by measurement noise or coarse aggregation.",
    "Design trade-offs emerge whenever optimizing peak output conflicts with durability margins, maintenance accessibility, material cost constraints, or extreme-event resilience.",
    "Comparative case studies highlight how small parameter perturbations amplify nonlinearly near critical thresholds, demanding conservative operating buffers in field deployments.",
    "Longitudinal monitoring combines continuous automated logging with periodic manual verification passes to distinguish genuine structural shifts from transient environmental spikes.",
    "Practitioners decompose complex assemblies into decoupled subsystems with well-defined interfaces so individual components can be inspected, replaced, or upgraded without cascading downtime.",
)


def _build_unique_passage(idx: int, target_words: int, rng: random.Random) -> str:
    topic, core_sentence = _DOMAIN_SEEDS[idx % len(_DOMAIN_SEEDS)]
    # Shuffle analysis sentences uniquely per idx and inject unique index identifiers.
    angles = list(_ANALYSIS_ANGLES)
    rng.shuffle(angles)
    header = (
        f"Field Monograph #{idx + 101} — {topic} Technical Briefing "
        f"(Archive Code {rng.randint(10000, 99999)}-{idx:02d}). "
    )
    parts: list[str] = [header, core_sentence]
    word_count = len(" ".join(parts).split())
    sec = 1
    while word_count < target_words:
        angle = angles[(sec - 1) % len(angles)]
        # Make each section uniquely phrased with topic, section index, and pseudo-observation.
        metric = round(rng.uniform(1.1, 98.7), 2)
        year = rng.randint(1965, 2025)
        span = (
            f"Section {sec} ({topic} survey #{idx + 1}.{sec}, {year}, index {metric}): "
            f"{angle} Investigators documented variance factor {round(metric * 0.13 + sec, 2)} "
            f"across {rng.randint(3, 19)} {topic.lower()} observation cohorts."
        )
        parts.append(span)
        word_count += len(span.split())
        sec += 1
    return " ".join(parts)


def build_diverse_memory_constrained_prompts(
    num_prompts: int,
    arrival_rate_rps: float,
    seed: int,
    max_tokens_interactive: int = 96,
    max_tokens_reasoning: int = 768,
    max_tokens_long_context: int = 256,
    enable_thinking: bool = True,
    fixed_output_length: bool = False,
) -> list[dict[str, Any]]:
    """Generate a memory-constrained mixed trace where zero prompts share a 64-token prefix."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    t = 0.0
    int_order = list(range(len(_INTERACTIVE_QUESTIONS)))
    rea_order = list(range(len(_REASONING_PROBLEMS)))
    lng_order = list(range(len(_DOMAIN_SEEDS)))
    rng.shuffle(int_order)
    rng.shuffle(rea_order)
    rng.shuffle(lng_order)
    int_c = rea_c = lng_c = 0

    for i in range(num_prompts):
        t += rng.expovariate(max(0.05, arrival_rate_rps))
        u = rng.random()
        if u < 0.45:
            domain_idx = lng_order[lng_c % len(lng_order)]
            lng_c += 1
            passage = _build_unique_passage(domain_idx + (lng_c // len(lng_order)) * 32, rng.randint(430, 620), rng)
            topic = _DOMAIN_SEEDS[domain_idx][0]
            text = (
                f"{passage}\n\n"
                f"Synthesize three engineering or scientific trade-offs specifically highlighted in this {topic} briefing."
            )
            prompts.append(
                {
                    "request_id": f"lng-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "long_context",
                    "prompt": text,
                    "max_tokens": max_tokens_long_context,
                    "enable_thinking": False,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
        elif u < 0.80:
            q_idx = rea_order[rea_c % len(rea_order)]
            rea_c += 1
            text = f"Problem {rng.randint(100, 999)}-{i}: {_REASONING_PROBLEMS[q_idx]}"
            prompts.append(
                {
                    "request_id": f"rea-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "reasoning",
                    "prompt": text,
                    "max_tokens": max_tokens_reasoning,
                    "enable_thinking": enable_thinking,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
        else:
            q_idx = int_order[int_c % len(int_order)]
            int_c += 1
            text = f"Topic Q-{rng.randint(100, 999)}-{i}: {_INTERACTIVE_QUESTIONS[q_idx]}"
            prompts.append(
                {
                    "request_id": f"int-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "interactive",
                    "prompt": text,
                    "max_tokens": max_tokens_interactive,
                    "enable_thinking": False,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
    return prompts


def build_regime_shift_prompts(
    num_prompts: int = 36,
    seed: int = 42,
    max_tokens_interactive: int = 96,
    max_tokens_reasoning: int = 768,
    max_tokens_long_context: int = 256,
    enable_thinking: bool = True,
    fixed_output_length: bool = False,
) -> list[dict[str, Any]]:
    """Build a 3-phase non-stationary trace (OServe-inspired):

    - Phase 1 (first 1/3): interactive burst (2.5 rps, tight 5s SLO)
    - Phase 2 (middle 1/3): reasoning + diverse long-context surge (1.5 rps, saturates KV)
    - Phase 3 (final 1/3): mixed recovery (1.8 rps, 60% interactive under lingering KV tail)
    """
    rng = random.Random(seed)
    n1 = num_prompts // 3
    n2 = (2 * num_prompts) // 3
    prompts: list[dict[str, Any]] = []
    t = 0.0
    int_c = rea_c = lng_c = 0

    for i in range(num_prompts):
        if i < n1:
            phase = 1
            t += rng.expovariate(2.5)
            wclass = "interactive"
        elif i < n2:
            phase = 2
            t += rng.expovariate(1.5)
            wclass = "reasoning" if (i % 2 == 0) else "long_context"
        else:
            phase = 3
            t += rng.expovariate(1.8)
            u = rng.random()
            if u < 0.60:
                wclass = "interactive"
            elif u < 0.80:
                wclass = "reasoning"
            else:
                wclass = "long_context"

        if wclass == "interactive":
            text = f"Brief {phase}.{i}.{rng.randint(10, 99)}: {_INTERACTIVE_QUESTIONS[int_c % len(_INTERACTIVE_QUESTIONS)]}"
            int_c += 1
            prompts.append(
                {
                    "request_id": f"int-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "interactive",
                    "prompt": text,
                    "max_tokens": max_tokens_interactive,
                    "enable_thinking": False,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "regime_phase": phase,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
        elif wclass == "reasoning":
            text = f"Task {phase}.{i}.{rng.randint(10, 99)}: {_REASONING_PROBLEMS[rea_c % len(_REASONING_PROBLEMS)]}"
            rea_c += 1
            prompts.append(
                {
                    "request_id": f"rea-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "reasoning",
                    "prompt": text,
                    "max_tokens": max_tokens_reasoning,
                    "enable_thinking": enable_thinking,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "regime_phase": phase,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
        else:
            domain_idx = lng_c % len(_DOMAIN_SEEDS)
            lng_c += 1
            passage = _build_unique_passage(domain_idx, rng.randint(460, 640), rng)
            topic = _DOMAIN_SEEDS[domain_idx][0]
            text = f"{passage}\n\nSummarize the key {topic} constraints and failure modes."
            prompts.append(
                {
                    "request_id": f"lng-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "long_context",
                    "prompt": text,
                    "max_tokens": max_tokens_long_context,
                    "enable_thinking": False,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "regime_phase": phase,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
    return prompts


def build_natural_4b_pressure_prompts(
    num_prompts: int = 24,
    arrival_rate_rps: float = 1.4,
    seed: int = 42,
    max_tokens_interactive: int = 96,
    max_tokens_reasoning: int = 768,
    max_tokens_long_context: int = 288,
    enable_thinking: bool = True,
    fixed_output_length: bool = False,
) -> list[dict[str, Any]]:
    """Build heavier long-context + reasoning prompts to saturate Qwen3-4B's natural ~5 GB T4 KV pool."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    t = 0.0
    int_c = rea_c = lng_c = 0
    for i in range(num_prompts):
        t += rng.expovariate(max(0.05, arrival_rate_rps))
        u = rng.random()
        if u < 0.55:
            domain_idx = lng_c % len(_DOMAIN_SEEDS)
            lng_c += 1
            # ~1000-1450 words (~1400-1900 tokens) -> ~200-275 MB KV per active request on 4B!
            passage = _build_unique_passage(domain_idx, rng.randint(950, 1350), rng)
            topic = _DOMAIN_SEEDS[domain_idx][0]
            text = (
                f"{passage}\n\n"
                f"Provide a structured technical synthesis of this {topic} report covering governing physics and trade-offs."
            )
            prompts.append(
                {
                    "request_id": f"lng-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "long_context",
                    "prompt": text,
                    "max_tokens": max_tokens_long_context,
                    "enable_thinking": False,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
        elif u < 0.80:
            text = f"Analytical Case {rng.randint(100, 999)}-{i}: {_REASONING_PROBLEMS[rea_c % len(_REASONING_PROBLEMS)]}"
            rea_c += 1
            prompts.append(
                {
                    "request_id": f"rea-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "reasoning",
                    "prompt": text,
                    "max_tokens": max_tokens_reasoning,
                    "enable_thinking": enable_thinking,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
        else:
            text = f"Query {rng.randint(100, 999)}-{i}: {_INTERACTIVE_QUESTIONS[int_c % len(_INTERACTIVE_QUESTIONS)]}"
            int_c += 1
            prompts.append(
                {
                    "request_id": f"int-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "interactive",
                    "prompt": text,
                    "max_tokens": max_tokens_interactive,
                    "enable_thinking": False,
                    "ignore_eos": fixed_output_length,
                    "prefix_group_id": None,
                    "prompt_features": extract_text_prompt_features(text),
                }
            )
    return prompts
