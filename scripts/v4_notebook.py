"""Build a self-contained Colab review with a separate opt-in T4 experiment."""

import base64
import hashlib
import json
import subprocess
from pathlib import Path

from scripts.colab_pair import INSTALL


def build():
    cells = []

    def cell(source, code=False):
        data = dict(
            cell_type="code" if code else "markdown", metadata={}, source=source.splitlines(True)
        )
        if code:
            compile(source, "notebook", "exec")
            data.update(outputs=[], execution_count=None)
        cells.append(data)

    cell("""# Headroom • Does v4 help?
Use a CPU runtime for the saved results. Run the first three code cells to inspect the eight T4 pairs and simulations. No keyring, repository checkout or command line is required.

**44 more responses met every timing deadline.** First tokens were slower. Both policies scored zero on exact answers. Retrieved means the expected six-digit code appeared without a competing code. Goodput counts timely responses per second regardless of correctness.""")
    cell(
        """import io
import pandas as pd
from IPython.display import display
gpu = pd.read_csv(io.StringIO({!r}))
display(gpu.groupby('policy')[['slo_passes','short','docs','correct','retrieved']].sum())
display(gpu.groupby('policy')[['goodput','ttft_p95_s','tpot_p95_s']].mean())
gpu.pivot(index='seed', columns='policy', values='slo_passes').plot.bar(
    figsize=(10,4), color=['#097666','#60599d'], ylim=(0,100), ylabel='On time out of 96')
""".format(Path("experiments/guarded_gpu.csv").read_text()),
        True,
    )
    cell("""## Simulation
Change the model or metric below. Each row averages two memory sizes and three windows for rates and delays. Counts are totals. The public windows use lengths and timing only. The policy called no_growth switches off v4's projection of future cache needs.""")
    cell(
        """model = '1_7' # @param ['0_6','1_7']
metric = 'goodput' # @param ['goodput','ttft95','ttfat95','preemptions','recomputed','failed']
sim = pd.read_csv(io.StringIO({!r}))
display(sim[sim.model == model].pivot(index='workload',columns='policy',values=metric).round(4))
""".format(Path("experiments/v4_summary.csv").read_text()),
        True,
    )
    cell("""## 17 measured transfer trials and the offline latency study
The GPU table uses the original v4 scheduler. Each setting has one seed. In the second table, credit is the experimental 640-token recovery rule. Its numbers are CPU projections on earlier parcel traffic. The joint target requires first-token P95 under 300 ms and at least 99% of requests on time.""")
    cell(
        f"""transfer = pd.read_csv(io.StringIO({Path("experiments/v4_transfer.csv").read_text()!r}))
tail = pd.read_csv(io.StringIO({Path("experiments/v4_tail_summary.csv").read_text()!r}))
display(transfer[['key','policy','hits','n','p95_ms','joint','correct','retrieved']])
display(tail[tail.kind.isin(['guarded_v4','credit'])][['condition','kind','mean_p95','attainment','joint_runs','runs']])
""",
        True,
    )
    cell("""## Optional new experiment on your own Colab T4
This step can consume compute units. Use a fresh T4 runtime and check your balance first. Select a group, switch run_gpu on and run only the next cell. It installs vLLM and Transformers, downloads the model and checks the resulting archive. A single group is exploratory. The full transfer plan runs 17 trials. A manual notebook session lacks the managed runner's balance checks.

**Save the download, then use Runtime → Disconnect and delete runtime**, including after an error. No sign-in code goes into this notebook.""")
    commit = subprocess.check_output(
        ["git", "rev-parse", "18cbac7122fd43ee5466cd3c2030a2a5fffff780^{commit}"], text=True
    ).strip()
    source = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=zip",
            commit,
            "headroom",
            "benchmarks",
            "configs/qwen3_revisions.json",
            "pyproject.toml",
            "README.md",
        ]
    )
    cell(
        f"""run_gpu = False # @param {{type:"boolean"}}
group = 'mixed920' # @param ['mixed920','prefix921','model922','model923','pressure924','thinking925','all']
if run_gpu:
    import os, sys, time, shutil, base64, subprocess, tempfile, hashlib, zipfile, io
    from pathlib import Path
    from google.colab import files
    device = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
    if 'T4' not in device:
        raise RuntimeError('Select a T4 first')
    start = time.monotonic()
    work = Path(tempfile.mkdtemp())
    source = base64.b64decode({base64.b64encode(source).decode()!r})
    if hashlib.sha256(source).hexdigest() != {hashlib.sha256(source).hexdigest()!r}:
        raise RuntimeError('Source archive damaged')
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        z.extractall(work)
    os.environ['HEADROOM_ARCHIVE_COMMIT'] = {commit!r}
    sys.path.insert(0,str(work))
"""
        + "\n".join("    " + line for line in INSTALL.splitlines())
        + """
    from benchmarks.campaign import plan, verify_campaign
    jobs = {k:v for k,v in plan('v4_transfer').items() if group=='all' or k.split('-')[0]==group}
    if not jobs:
        raise ValueError(group)
    for key, settings in jobs.items():
        print(key,settings['policy'],flush=True)
        args = [sys.executable,'-m','benchmarks.pilot','--output','runs/'+key]
        for k,v in settings.items():
            args.append('--'+k.replace('_','-'))
            if v is not True:
                args.append(str(v))
        subprocess.run(args, cwd=work, check=True, env=dict(os.environ,VLLM_BATCH_INVARIANT='0'),
                       timeout=max(1,3600-(time.monotonic()-start)))
    artifact = shutil.make_archive(str(work/'headroom-'+group),'zip',work/'runs')
    verify_campaign(artifact,jobs,os.environ['HEADROOM_ARCHIVE_COMMIT'])
    files.download(artifact)
else:
    print('Saved results only. No GPU jobs requested.')
""",
        True,
    )
    return dict(
        nbformat=4,
        nbformat_minor=4,
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3")),
        cells=cells,
    )


if __name__ == "__main__":
    Path("Headroom-v4.ipynb").write_text(json.dumps(build(), indent=1))
