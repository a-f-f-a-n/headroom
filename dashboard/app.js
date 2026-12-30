"use strict";
const $ = (s) => document.getElementById(s),
  svg = (w, h, body) =>
    `<svg width="100%" height="100%" viewBox="0 0 ${w} ${h}" aria-hidden="true">${body}</svg>`;
const paths = {
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  bars: "M4 20v-8m7 8V4m7 16V8",
  info: "M12 22a10 10 0 1 1 0-20 10 10 0 1 1 0 20 M12 11v5m0-9v.1",
  layers: "m12 3 10 5-10 5L2 8z M2 12l10 5 10-5M2 16l10 5 10-5",
  down: "m6 9 6 6 6-6",
  gpu: "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  queue: "M3 5h18v5H3zM3 14h18v5H3zM7 7.5h1M7 16.5h1",
  check: "M22 12a10 10 0 1 1-3-7M8 11l4 4L22 4",
  play: "M7 4v16l13-8z",
  pause: "M8 5v14m8-14v14",
  restart: "M3 11a9 9 0 1 1 2 7M3 4v7h7",
  git: "M9 21c-1 0-1-1-1-2-3 1-4-1-5-2m5 5v-4a3 3 0 0 1 1-2C4 15 2 13 2 9c0-2 1-3 2-4l.1-3 4 1.5a14 14 0 0 1 8 0L20 2v3c1 1 2 2 2 4 0 4-2 6-7 7a3 3 0 0 1 1 2v4",
};
const icon = (k) =>
  `<i><svg viewBox="0 0 24 24" stroke="currentColor" stroke-width="${k === "pause" ? 3 : 1.8}" stroke-linecap="round" stroke-linejoin="round" fill="${k === "play" ? "currentColor" : "none"}"><path d="${paths[k]}"/></svg></i>`;
document
  .querySelectorAll("[data-i]")
  .forEach((e) => (e.outerHTML = icon(e.dataset.i)));
const names = {
  guarded_v4_table: "Calibrated v4",
  guarded_v4_table_async: "Async calibrated v4",
  guarded_v4_hybrid: "Hybrid v4",
  guarded_v4_page: "One-page v4",
  guarded_v4_online: "Online v4",
  guarded_v4: "Guarded v4",
  headroom_adaptive_v2: "Adaptive v2",
  headroom_adaptive_v2_async: "Async v2",
  fcfs_async: "Stock vLLM · async",
  fcfs: "Stock vLLM",
};
const colors = ["#04846b", "#7661c8", "#3277cb", "#af6a13"];
const put = (id, value) => ($(id).textContent = value);
const show = (title, html) => {
  put("dialogTitle", title);
  $("description").innerHTML = html;
  document.querySelector("dialog").showModal();
};
$("close").onclick = () => document.querySelector("dialog").close();
$("help").onclick = () =>
  show(
    "Reading the monitor",
    `<p><b>Replay</b> follows a T4 trial with 96 parcel queries or 18 mixed requests. Scrub the chart, change speed or select a decision to inspect a single scheduler turn.</p><p><b>Prefill</b> reads input tokens. <b>Decode</b> generates the next tokens for active answers. A mixed turn does both. The GPU shares a token budget across these tasks.</p><p><b>KV cache</b> stores prior attention state. Active requests occupy running slots. Queued requests wait for admission.</p><p><b>Deadline attainment</b> counts completed answers meeting every timing target. Answer accuracy is scored separately. TTFT measures first-token delay. TPOT measures average time per subsequent token. P95 is the 95th percentile.</p><p><b>Live mode</b> follows a local pilot with <code>python demo.py --live RUN_DIRECTORY</code>. Stock vLLM lacks internal scheduler telemetry.</p>`,
  );
let run,
  t = 0,
  playing = false,
  live = false,
  series = [],
  selected = "guarded_v4_table",
  stamp = performance.now(),
  lastDraw = 0;
const end = () => run.samples.at(-1)?.[0] || 0;
const fmt = (n, d = 0) => Number(n).toFixed(d);
const last = (points, time) => {
  let a = 0,
    b = points.length;
  while (a < b) {
    const mid = (a + b) >> 1;
    if (points[mid][0] <= time) a = mid + 1;
    else b = mid;
  }
  return a - 1;
};
const poly = (pts) =>
  pts
    .map(([x, y], i) => (i ? "L" : "M") + fmt(x, 2) + " " + fmt(y, 2))
    .join(" ");
const gradient = (id, color) =>
  `<defs><linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1"><stop stop-color="${color}" stop-opacity=".32"/><stop offset="1" stop-color="${color}" stop-opacity=".01"/></linearGradient></defs>`;
function spark(values, index) {
  const v = values.filter((x) => x != null);
  if (v.length < 2) return "";
  const hi = Math.max(...v),
    lo = Math.min(...v);
  const points = v.map((n, i) => [
    (100 * i) / (v.length - 1),
    34 - (hi === lo ? 15 : ((n - lo) * 29) / (hi - lo)),
  ]);
  const path = poly(points);
  return svg(
    100,
    40,
    gradient("s" + index, colors[index]) +
      `<path d="${path}L100 40H0Z" fill="url(#s${index})"/><path d="${path}" fill="none" stroke="${colors[index]}" stroke-width="1.8" stroke-linejoin="round"/>`,
  );
}
function prepare() {
  series = run.samples.map(([at, gpu, tokens, done, hits]) => {
    const prev = run.samples[Math.max(0, last(run.samples, at - 1))];
    const step = run.steps[last(run.steps, at)];
    const rate = (tokens - prev[2]) / Math.max(1, at - prev[0]);
    return [
      at,
      rate,
      gpu,
      step?.[4],
      step?.[2],
      done ? (100 * hits) / done : null,
    ];
  });
}
function metrics(idx, step) {
  const sample = run.samples[idx],
    gpu = sample[1],
    done = sample[3],
    hits = sample[4];
  const data = [
    ["gpu", "GPU utilization", gpu, "%", "NVIDIA T4"],
    ["layers", "KV-cache occupancy", step?.[4], "%", "Cache blocks in use"],
    [
      "queue",
      "Active requests",
      step?.[2],
      "",
      step ? step[3] + " queued" : "No scheduler trace",
    ],
    [
      "check",
      "Deadline attainment",
      done && !run.forced ? (100 * hits) / done : null,
      "%",
      run.forced ? "Fixed output lengths" : hits + " of " + done + " on time",
    ],
  ];
  $("metrics").innerHTML = data
    .map(
      ([ic, title, n, unit, desc], i) =>
        `<article class="metric" style="--accent:${colors[i]}"><div class="label">${icon(ic)}${title}</div><div class="value">${n == null ? "—" : fmt(n, i === 3 || i === 1 ? 1 : 0) + "<small>" + unit + "</small>"}</div><p>${i === 0 && live ? "Last GPU sample" : desc}</p><div class="spark">${
          run.forced && i === 3
            ? ""
            : spark(
                series
                  .slice(Math.max(0, idx - 55), idx + 1)
                  .map((r) => r[i + 2]),
                i,
              )
        }</div></article>`,
    )
    .join("");
}
function throughput(idx) {
  const w = $("graph").clientWidth,
    h = $("graph").clientHeight;
  if (!w || !h) return;
  const min = series[0][0],
    scale = Math.max(0.1, end() - min);
  const max = Math.max(
    50,
    Math.ceil(Math.max(...series.map((r) => r[1])) / 50) * 50,
  );
  const x = (v) => 38 + ((w - 53) * (v - min)) / scale,
    y = (v) => h - 23 - ((h - 36) * v) / max;
  let body = gradient("shade", "#54e5be");
  for (let i = 0; i <= 4; i++) {
    const value = (max * i) / 4,
      yy = y(value);
    body += `<path stroke="#304a4d" stroke-dasharray="3 4" d="M38 ${yy}H${w - 14}"/><text x="28" y="${yy + 4}" fill="#a5bdbf" text-anchor="end" font-size="11">${fmt(value)}</text>`;
  }
  const ticks = w < 450 ? 4 : 8;
  for (let i = 0; i <= ticks; i++) {
    const v = min + (scale * i) / ticks;
    body += `<text x="${x(v)}" y="${h - 3}" fill="#a5bdbf" text-anchor="middle" font-size="11">${fmt(v, scale < 10 ? 1 : 0)}s</text>`;
  }
  const pts = series.map(([a, n]) => [x(a), y(n)]);
  const line = poly(pts.slice(0, idx + 1)),
    [xx, yy] = pts[idx];
  body += `<path d="${poly(pts)}" stroke="#527073" stroke-width="1.4" fill="none"/><path d="${line}L${xx} ${y(0)}H38Z" fill="url(#shade)"/><path d="${line}" fill="none" stroke="#74efcb" stroke-width="2.4" stroke-linejoin="round"/><path d="M${xx} 7V${y(0)}" stroke="#72dfc7" stroke-dasharray="4 4"/><circle cx="${xx}" cy="${yy}" r="5" fill="#80ffdc" stroke="#133934" stroke-width="2"/>`;
  $("graph").innerHTML = svg(w, h, body);
}
function feed(i) {
  const rows = run.steps.slice(Math.max(0, i - 6), i + 1).reverse();
  put("step", i >= 0 ? "Step " + run.steps[i][1] : "");
  $("feed").innerHTML =
    rows
      .map(([at, no, active, q, kv, d, p], j) => {
        const type = p && d ? "Mixed" : p ? "Prefill" : d ? "Decode" : "Idle";
        return `<button class="event" data-idx="${i - j}" title="Inspect step ${no}"><time>${fmt(at, 2)}s</time><b class="${type.toLowerCase()}">${type}</b><span>${[p ? p + " input" : "", d ? d + " decode" : ""].filter(Boolean).join(" + ") || "No grant"}</span></button>`;
      })
      .join("") ||
    '<p class="empty">No scheduler decisions available at this time.</p>';
}
$("feed").onclick = (e) => {
  const el = e.target.closest("button");
  if (!el) return;
  const [at, no, active, q, kv, d, p, limit, missed, debt] =
    run.steps[+el.dataset.idx];
  pause();
  if (!live) {
    t = at;
    render();
  }
  show(
    "Scheduler step " + no,
    `<p>At ${fmt(at, 3)} s, the scheduler granted <b>${p} input tokens</b> and <b>${d} decode tokens</b> within a ${limit}-token limit.</p><p>${active} active requests · ${q} waiting · ${fmt(kv, 1)}% KV occupancy</p><p>${missed} ready decoders received no grant this turn. ${debt ? "Estimated outstanding GPU work was " + fmt(debt, 1) + " ms." : ""}</p>`,
  );
};
function render() {
  if (!series.length) return;
  const idx = Math.max(0, last(series, t)),
    stepIdx = last(run.steps, t);
  metrics(idx, run.steps[stepIdx]);
  feed(stepIdx);
  throughput(idx);
  put("speed", fmt(series[idx][1]));
  put("phase", live ? run.status : "1s window");
  $("seek").value = (t / end()) * 10000;
  put("time", fmt(t, 1) + " / " + fmt(end(), 1) + " s");
}
function pause() {
  playing = false;
  $("play").innerHTML = icon("play");
  $("play").setAttribute("aria-label", "Play");
}
function toggle() {
  if (playing) {
    pause();
    return;
  }
  if (t >= end()) t = 0;
  playing = true;
  stamp = performance.now();
  $("play").innerHTML = icon("pause");
  $("play").setAttribute("aria-label", "Pause");
}
function frame(now) {
  if (playing && !document.hidden) {
    t = Math.min(end(), t + ((now - stamp) * Number($("pace").value)) / 1000);
    if (t >= end()) pause();
    if (now - lastDraw > 80 || !playing) {
      render();
      lastDraw = now;
    }
  }
  stamp = now;
  requestAnimationFrame(frame);
}
$("play").onclick = toggle;
$("reset").onclick = () => {
  pause();
  t = 0;
  render();
};
$("seek").oninput = (e) => {
  pause();
  t = (end() * e.target.value) / 10000;
  render();
};
$("graph").onclick = (e) => {
  if (live) return;
  pause();
  t =
    end() *
    Math.max(
      0,
      Math.min(
        1,
        (e.clientX - $("graph").getBoundingClientRect().left - 38) /
          ($("graph").clientWidth - 53),
      ),
    );
  render();
};
const table = (g, interactive) =>
  g
    .map(
      (r) =>
        `<tr ${interactive ? 'data-policy="' + r.policy + '"' : ""} class="${interactive && r.policy === selected ? "selected" : ""}"><td>${interactive ? "<button>" + names[r.policy] + "</button>" : names[r.policy]}</td><td>${fmt(r.ttft)} ms</td><td>${fmt(r.tpot, 1)} ms</td><td>${fmt(r.goodput, 2)}</td><td><span class="line"><u style="width:${+r.attainment}%"></u></span>${fmt(r.attainment, 2)}%</td></tr>`,
    )
    .join("");
const stats = DATA.stats.sort((a, b) => b.goodput - a.goodput);
const mixed = DATA.transfer
  .filter((r) => r.workload === "mixed_lookup")
  .map((r) => ({ ...r, policy: "mixed-" + r.policy }))
  .sort((a, b) => b.goodput - a.goodput);
for (const row of mixed) names[row.policy] = names[row.policy.slice(6)];
function options(label, rows) {
  return (
    `<optgroup label="${label}">` +
    rows
      .map((r) => `<option value="${r.policy}">${names[r.policy]}</option>`)
      .join("") +
    "</optgroup>"
  );
}
$("policy").innerHTML =
  options("Parcel retrieval", stats) + options("Mixed reasoning", mixed);
function choose(policy) {
  pause();
  selected = policy;
  live = policy === "live";
  $("policy").value = policy;
  const reasoning = policy.startsWith("mixed-");
  $("stats").innerHTML = table(reasoning ? mixed : stats, true);
  put(
    "scope",
    reasoning
      ? "1 seed · 18 requests per policy"
      : "5 paired seeds · 480 requests per policy",
  );
  put(
    "compareNote",
    reasoning
      ? "Select a scheduler to replay seed 1631. Each run had one length stop. Stock vLLM lacks internal scheduler events."
      : "Select a scheduler to replay seed 1501. The table shows five-seed means and pooled attainment.",
  );
  $("playback").hidden = live;
  $("liveNote").hidden = !live;
  if (live) {
    poll();
    return;
  }
  put("status", "T4 replay");
  $("context").innerHTML = reasoning
    ? "Qwen3-0.6B <b>·</b> Mixed reasoning <b>·</b> 4 requests/s <b>·</b> Seed 1631"
    : "Qwen3-0.6B <b>·</b> Parcel retrieval <b>·</b> 6 requests/s <b>·</b> Seed 1501";
  run = DATA.runs.find((r) => r.policy === policy);
  prepare();
  t = end() * 0.68;
  render();
}
$("stats").onclick = (e) => {
  const row = e.target.closest("tr");
  if (row) choose(row.dataset.policy);
};
$("policy").onchange = (e) => choose(e.target.value);
async function poll(first = false) {
  try {
    const res = await fetch("/live", { cache: "no-store" });
    if (!res.ok) throw Error();
    const data = await res.json();
    if (!data) return;
    if (first) {
      $("policy").add(new Option("Local GPU session", "live"));
      choose("live");
      return;
    }
    if (!live) return;
    run = data;
    put("status", run.status);
    put(
      "context",
      [
        run.model,
        names[run.policy + (run.asyncMode ? "_async" : "")] || run.policy,
        "Local pilot",
      ]
        .filter(Boolean)
        .join(" · "),
    );
    if (!run.samples.length) {
      series = [];
      put("liveNote", "Waiting for local telemetry…");
      $("metrics").innerHTML = "";
      $("feed").innerHTML = "";
      $("graph").innerHTML = "";
      put("speed", "—");
      put("step", "");
      put("phase", "Waiting");
      return;
    }
    put(
      "liveNote",
      "Local benchmark · " + fmt(end(), 1) + " s elapsed · " + run.status,
    );
    prepare();
    t = end();
    render();
  } catch {
    if (live) {
      put("status", "Offline");
      put("liveNote", "Connection lost. Retrying…");
    }
  }
}
function benchmarks() {
  const g = DATA.capacity;
  if (!g.length) return;
  const policies = [...new Set(g.map((r) => r.policy))],
    rates = [...new Set(g.map((r) => +r.rate))];
  const metric = $("measure").value;
  put("chartTitle", $("measure").selectedOptions[0].text);
  $("limits").innerHTML = policies
    .map((p, i) => {
      let highest = 0;
      for (const row of g.filter((r) => r.policy === p)) {
        if (row.passed !== "True") break;
        highest = row.rate;
      }
      return `<article class="metric" style="--accent:${colors[i]}"><div class="label">${icon("bars")}${names[p]}</div><div class="value">${highest ? highest + " <small>req/s</small>" : "None"}</div><p>Highest contiguous rate</p></article>`;
    })
    .join("");
  $("keys").innerHTML = policies
    .map(
      (p, i) =>
        `<span><b style="background:${colors[i]}"></b>${names[p]}</span>`,
    )
    .join("");
  const w = $("frontier").clientWidth,
    h = 255;
  if (!w) return;
  const top =
    metric === "attainment"
      ? 100
      : Math.ceil(Math.max(...g.map((r) => +r[metric])) / 4) * 4;
  const x = (r) => 48 + ((w - 68) * (r - rates[0])) / (rates.at(-1) - rates[0]),
    y = (v) => h - 26 - ((h - 42) * v) / top;
  let body = "";
  for (let i = 0; i <= 4; i++) {
    const v = (top * i) / 4;
    body += `<path d="M48 ${y(v)}H${w - 20}" stroke="#e3eaeb"/><text x="39" y="${y(v) + 4}" fill="#52646b" text-anchor="end" font-size="11">${v}</text>`;
  }
  for (const rate of rates)
    body += `<text x="${x(rate)}" y="247" text-anchor="middle" fill="#52646b" font-size="11">${rate}</text>`;
  for (const [i, p] of policies.entries()) {
    const pts = g
      .filter((r) => r.policy === p)
      .map((r) => [x(+r.rate), y(+r[metric]), r]);
    body += `<path d="${poly(pts)}" stroke="${colors[i]}" fill="none" stroke-width="2.5"/>`;
    for (const [xx, yy, r] of pts)
      body += `<circle cx="${xx}" cy="${yy}" r="4" fill="${colors[i]}" stroke="white"><title>${names[p]} · ${r.rate} req/s · ${fmt(r[metric], 2)}</title></circle>`;
  }
  if (!$("load").options.length) {
    $("load").innerHTML = rates
      .map((r) => `<option value="${r}">${r} req/s · 3 seeds</option>`)
      .join("");
    for (const rate of new Set(DATA.guarded.map((r) => r.rate))) {
      $("load").add(new Option(rate + " req/s · 72 s · guarded", "guarded-" + rate));
    }
    for (const rate of new Set(DATA.sustained.map((r) => r.rate))) {
      $("load").add(new Option(rate + " req/s · 72 s · original", "long-" + rate));
    }
    $("load").value = "guarded-6";
  }
  const [offered, study] = $("load").value.split("-").reverse();
  const guarded = study === "guarded";
  const detail = guarded ? DATA.guarded : study ? DATA.sustained : g;
  const atRate = detail.filter((r) => r.rate === offered);
  $("byRate").innerHTML = atRate
    .map((r) => {
      const pass = r.passed === "True";
      return `<tr><td>${names[r.policy]}</td><td>${fmt(r.worst_ttft || r.ttft)} ms</td><td>${fmt(r.tpot, 1)} ms</td><td>${fmt(r.goodput, 2)}</td><td>${r.hits} / ${r.n}</td><td><b class="gate ${pass ? "pass" : ""}">${pass ? "Pass" : "Miss"}</b></td></tr>`;
    })
    .join("");
  put(
    "window",
    guarded
      ? "72 seconds each on seeds 1641–1643. Both v4 variants use the admission guard. The table shows the worst first-token P95 across seeds. The chart shows the earlier short sweep."
      : study
        ? "Original 72-second trial on seed 1641 before the admission guard. The chart shows the earlier short sweep."
        : "Choose a point on the chart to inspect the worst first-token P95 and mean per-token P95 across three seeds.",
  );
  if (!study)
    body =
      `<path d="M${x(+offered)} 12V${h - 26}" stroke="#8ca9a2" stroke-dasharray="4 4"/>` +
      body;
  $("frontier").innerHTML = svg(w, h, body);
  $("frontier").onclick = (e) => {
    const cursor = e.clientX - $("frontier").getBoundingClientRect().left;
    $("load").value = rates.reduce((a, b) =>
      Math.abs(x(a) - cursor) < Math.abs(x(b) - cursor) ? a : b,
    );
    benchmarks();
  };
  const cases = {
    1611: "Azure trace",
    1612: "BurstGPT trace",
    1621: "Qwen3-1.7B",
    1622: "Qwen3-4B",
    1631: "Mixed reasoning",
  };
  if (!$("scenario").options.length)
    $("scenario").innerHTML = Object.entries(cases)
      .map(([k, v]) => `<option value="${k}">${v}</option>`)
      .join("");
  const rows = DATA.transfer.filter((r) => r.seed === $("scenario").value);
  $("probes").innerHTML = table(rows, false);
  const r = rows[0];
  if (r)
    put(
      "details",
      `One seed · ${r.n} requests per scheduler · ${r.rate} req/s · Qwen3-${r.model}. ` +
        (r.forced === "True"
          ? "Public arrival spacing rescaled to the test rate. Synthetic input tokens and forced output lengths measure timing only."
          : "Natural stopping. Deadline attainment measures delivery, independent of answer accuracy."),
    );
}
$("load").onchange =
  $("measure").onchange =
  $("scenario").onchange =
    benchmarks;
function route() {
  const bench = location.hash === "#benchmarks";
  $("monitor").hidden = bench;
  $("benchmarks").hidden = !bench;
  $("home").classList.toggle("current", !bench);
  $("bench").classList.toggle("current", bench);
  if (bench) {
    pause();
    benchmarks();
  } else render();
}
window.onhashchange = route;
window.onresize = () =>
  location.hash === "#benchmarks" ? benchmarks() : render();
choose(selected);
route();
requestAnimationFrame(frame);
if (location.protocol !== "file:") {
  poll(true);
  setInterval(() => {
    if (live && !document.hidden) poll();
  }, 400);
}
