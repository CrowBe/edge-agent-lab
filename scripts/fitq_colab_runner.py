#!/usr/bin/env python3
"""Automated Google Colab sm_80+ GPU runner for FITQ 2.0 quantization, eval, and HF upload.

Usage examples:
  # Wait for first available G4 / A100 / L4, quantize LFM3-1.7B + Nanbeige4.3-3B (+Dflash2),
  # save eval reports to results/fitq/, upload private repos to CrowBe/*, and stop the VM:
  python3 scripts/fitq_colab_runner.py --targets lfm3-1.7b nanbeige4.3-3b --bpws 4.0 3.0 --upload-private

  # Run full 4-model edge matrix (LFM3-1.7B, Nanbeige4.3-3B + Dflash2, Qwen3.5-4B, Nanbeige4.1-3B):
  python3 scripts/fitq_colab_runner.py --targets all --bpws 4.0 3.0 --upload-private

  # Dry-run remote script generation locally without touching Colab:
  python3 scripts/fitq_colab_runner.py --targets lfm3-1.7b nanbeige4.3-3b --print-remote-script
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_PATH = REPO_ROOT / "patches" / "fitq-edge-models.patch"
RESULTS_DIR = REPO_ROOT / "results" / "fitq"

TARGETS: dict[str, dict] = {
    "lfm3-1.7b": {
        "repo_id": "LiquidAI/LFM3-1.7B",
        "short_name": "LFM3-1.7B",
        "license": "apache-2.0",
        "drafter_repo": None,
        "extra_flags": [],
        "heal_below_bpw": 4.01,
    },
    "nanbeige4.3-3b": {
        "repo_id": "Nanbeige/Nanbeige4.3-3B",
        "short_name": "Nanbeige4.3-3B",
        "license": "apache-2.0",
        "drafter_repo": "Nanbeige/Nanbeige4.3-3B-Dflash2",
        "drafter_short_name": "Nanbeige4.3-3B-Dflash2",
        "extra_flags": [],
        "heal_below_bpw": 4.01,
    },
    "qwen3.5-4b": {
        "repo_id": "Qwen/Qwen3.5-4B",
        "short_name": "Qwen3.5-4B",
        "license": "apache-2.0",
        "drafter_repo": None,
        "extra_flags": [],
        "heal_below_bpw": 3.51,
    },
    "nanbeige4.1-3b": {
        "repo_id": "Nanbeige/Nanbeige4.1-3B",
        "short_name": "Nanbeige4.1-3B",
        "license": "apache-2.0",
        "drafter_repo": None,
        "extra_flags": [],
        "heal_below_bpw": 3.51,
    },
}


def build_remote_script(
    targets: list[str],
    bpws: list[float],
    *,
    fast_conversion: bool,
    upload_private: bool,
    hf_namespace: str,
    run_drafter: bool,
) -> str:
    cfg = {
        "targets": [TARGETS[t] for t in targets],
        "bpws": bpws,
        "fast_conversion": fast_conversion,
        "upload_private": upload_private,
        "hf_namespace": hf_namespace,
        "run_drafter": run_drafter,
    }
    cfg_json = json.dumps(cfg, indent=2)
    return f'''#!/usr/bin/env python3
import json, os, shutil, subprocess, sys, time
from pathlib import Path

CFG = json.loads({cfg_json!r})
WORKDIR = Path("/content/fitq_run")
FITQ_DIR = Path("/content/fitq")
PATCH_FILE = Path("/content/fitq-edge-models.patch")
SUMMARY_DIR = WORKDIR / "summaries"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)


def run(cmd, *, cwd=None, check=True):
    print(f"\\n>>> $ {{' '.join(str(c) for c in cmd)}}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check)


def fmt_bpw(bpw: float) -> str:
    return f"{{bpw:.1f}}bpw" if abs(bpw * 10 - round(bpw * 10)) < 1e-6 else f"{{bpw:.2f}}bpw"


def write_model_card(out_dir: Path, base_repo: str, short_name: str, bpw_label: str, eval_data: dict | None, heal_data: dict | None):
    kl = None
    top1 = None
    if isinstance(eval_data, dict):
        for k in ("kl", "mean_kl", "kl_div", "general_kl"):
            if k in eval_data:
                kl = eval_data[k]
                break
        if kl is None and isinstance(eval_data.get("summary"), dict):
            kl = eval_data["summary"].get("kl") or eval_data["summary"].get("mean_kl")
            top1 = eval_data["summary"].get("top1_match") or eval_data["summary"].get("top1")
        if top1 is None:
            top1 = eval_data.get("top1_match") or eval_data.get("top1")
    size_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    size_gb = size_bytes / 1e9
    lines = [
        "---",
        f"base_model: {{base_repo}}",
        "tags:",
        "  - fitq",
        "  - fitq2",
        "  - quantized",
        "  - edge-agent-lab",
        "---",
        "",
        f"# {{short_name}} — FITQ 2.0 ({{bpw_label}})",
        "",
        f"FITQ 2.0 quantized checkpoint of [`{{base_repo}}`](https://huggingface.co/{{base_repo}}), produced using [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq).",
        "",
        "## Checkpoint Summary",
        "",
        f"- **Base model:** `{{base_repo}}`",
        f"- **Target bitrate:** `{{bpw_label}}`",
        f"- **On-disk size:** `{{size_gb:.2f}} GB`",
        f"- **Conversion mode:** `{{'fast-conversion (2-sided H_out)' if CFG['fast_conversion'] else 'full Fisher + 2-sided H_out'}}`",
        f"- **+0 B FP32 row-scale heal:** `{{'applied' if heal_data else 'not applied'}}`",
    ]
    if kl is not None:
        lines.append(f"- **Held-out KL divergence vs BF16:** `{{kl}}`")
    if top1 is not None:
        lines.append(f"- **Held-out Top-1 token match:** `{{top1}}`")
    lines += [
        "",
        "Full raw verification and evaluation metrics are included in `eval_report.json` (and `heal_report.json` when healed).",
        "",
        "## Attribution",
        "",
        f"- Upstream weights: `{{base_repo}}`",
        "- Quantizer: [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (Apache-2.0)",
        "",
    ]
    (out_dir / "README.md").write_text("\\n".join(lines), encoding="utf-8")


def main():
    t0 = time.time()
    run(["nvidia-smi"])
    run(["df", "-h", "/content"])

    # 1. Clone & patch Morrowmake/fitq
    if FITQ_DIR.exists():
        shutil.rmtree(FITQ_DIR)
    run(["git", "clone", "--depth", "1", "https://github.com/Morrowmake/fitq.git", str(FITQ_DIR)])
    if PATCH_FILE.is_file():
        run(["git", "-C", str(FITQ_DIR), "apply", str(PATCH_FILE)])
    run([sys.executable, "-m", "pip", "install", "-q", "-U", "pip", "huggingface_hub", "pytest"])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "-e", f"{{FITQ_DIR}}[cuda]"])

    # 2. Probe GPU & run plugin contract/parity pytest
    run(["fitq", "probe"])
    run([
        sys.executable, "-m", "pytest",
        str(FITQ_DIR / "tests/test_arch_plugin_contract.py"),
        str(FITQ_DIR / "tests/test_nanbeige_loop.py"),
        str(FITQ_DIR / "tests/test_lfm3.py"),
        "-v",
    ])

    hf_api = None
    if CFG["upload_private"]:
        from huggingface_hub import HfApi
        tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
        hf_api = HfApi(token=tok)
        who = hf_api.whoami()
        print("HF authenticated as:", who.get("name"), flush=True)

    all_results = []
    for spec in CFG["targets"]:
        repo_id = spec["repo_id"]
        short = spec["short_name"]
        drafter_repo = spec.get("drafter_repo")
        first_out_dir = None

        # Keep shared H_out / sensitivity from the first bpw across multiple bpws of the same model,
        # using a distinct --work directory per bpw (to avoid pipeline_state.json signature mismatch), then purge.
        work_dirs = []
        hout_reuse = None
        sens_reuse = None

        for idx, bpw in enumerate(CFG["bpws"]):
            bpw_label = fmt_bpw(bpw)
            out_dir = WORKDIR / f"{{short}}-FITQ2-{{bpw_label}}"
            if out_dir.exists():
                shutil.rmtree(out_dir)

            bpw_work = WORKDIR / f"work_{{short}}_{{bpw_label}}"
            if bpw_work.exists():
                shutil.rmtree(bpw_work)
            bpw_work.mkdir(parents=True, exist_ok=True)
            work_dirs.append(bpw_work)

            keep_first_work = (idx == 0 and len(CFG["bpws"]) > 1)
            cmd = [
                "fitq", "convert", repo_id, str(out_dir),
                "--bpw", str(bpw),
                "--eval", "-y",
                "--work", str(bpw_work),
            ]
            if CFG["fast_conversion"]:
                cmd.append("--fast-conversion")
            if bpw <= spec.get("heal_below_bpw", 3.51):
                cmd.append("--heal")
            if keep_first_work:
                cmd.append("--keep-work")
            if hout_reuse and (hout_reuse / "manifest.json").is_file():
                cmd += ["--hout", str(hout_reuse)]
            if sens_reuse and sens_reuse.is_dir() and any(sens_reuse.iterdir()):
                cmd += ["--sensitivity", str(sens_reuse)]
            cmd += spec.get("extra_flags", [])

            step_t0 = time.time()
            run(cmd)
            run(["fitq", "verify", str(out_dir)])
            elapsed = round(time.time() - step_t0, 1)

            if first_out_dir is None:
                first_out_dir = out_dir
            if keep_first_work:
                if (bpw_work / "hout" / "manifest.json").is_file():
                    hout_reuse = bpw_work / "hout"
                if (bpw_work / "sensitivity").is_dir() and any((bpw_work / "sensitivity").iterdir()):
                    sens_reuse = bpw_work / "sensitivity"
                # Drop layer checkpoints from bpw #0 once assembled; keep hout + sensitivity for bpw #1+.
                shutil.rmtree(bpw_work / "layers", ignore_errors=True)

            eval_path = out_dir / "eval_report.json"
            heal_path = out_dir / "heal_report.json"
            eval_data = json.loads(eval_path.read_text()) if eval_path.is_file() else None
            heal_data = json.loads(heal_path.read_text()) if heal_path.is_file() else None

            write_model_card(out_dir, repo_id, short, bpw_label, eval_data, heal_data)

            rec = {{
                "base_repo": repo_id,
                "short_name": short,
                "bpw": bpw,
                "bpw_label": bpw_label,
                "elapsed_s": elapsed,
                "size_bytes": sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()),
                "eval_report": eval_data,
                "heal_report": heal_data,
                "hf_repo": None,
            }}

            if hf_api is not None:
                dst_repo = f"{{CFG['hf_namespace']}}/{{short}}-FITQ2-{{bpw_label}}"
                hf_api.create_repo(repo_id=dst_repo, private=True, exist_ok=True)
                hf_api.upload_folder(folder_path=str(out_dir), repo_id=dst_repo, repo_type="model")
                rec["hf_repo"] = dst_repo
                print(f"Uploaded private repo: https://huggingface.co/{{dst_repo}}", flush=True)

            all_results.append(rec)
            (SUMMARY_DIR / f"{{short}}_{{bpw_label}}.json").write_text(json.dumps(rec, indent=2))

            # Keep first_out_dir until drafter finishes; delete other uploaded outputs to preserve disk
            if hf_api is not None and out_dir != first_out_dir:
                shutil.rmtree(out_dir, ignore_errors=True)

        # Convert paired speculative drafter (e.g. Nanbeige4.3-3B-Dflash2) once per base model
        if CFG["run_drafter"] and drafter_repo and first_out_dir and first_out_dir.is_dir():
            dshort = spec.get("drafter_short_name", f"{{short}}-Drafter")
            for lin_mode, suffix in [("plain8", "8.00bpw"), ("fq6", "6.00bpw")]:
                d_out = WORKDIR / f"{{dshort}}-FITQ2-{{suffix}}"
                if d_out.exists():
                    shutil.rmtree(d_out)
                dcmd = ["fitq", "drafter", drafter_repo, str(first_out_dir), str(d_out), "--linear", lin_mode]
                run(dcmd)
                run(["fitq", "verify", str(d_out)])
                if hf_api is not None:
                    dst_repo = f"{{CFG['hf_namespace']}}/{{dshort}}-FITQ2-{{suffix}}"
                    hf_api.create_repo(repo_id=dst_repo, private=True, exist_ok=True)
                    hf_api.upload_folder(folder_path=str(d_out), repo_id=dst_repo, repo_type="model")
                    print(f"Uploaded private drafter repo: https://huggingface.co/{{dst_repo}}", flush=True)
                all_results.append({{
                    "base_repo": drafter_repo,
                    "short_name": dshort,
                    "bpw_label": suffix,
                    "linear_mode": lin_mode,
                    "size_bytes": sum(p.stat().st_size for p in d_out.rglob("*") if p.is_file()),
                    "hf_repo": f"{{CFG['hf_namespace']}}/{{dshort}}-FITQ2-{{suffix}}" if hf_api else None,
                }})
                if hf_api is not None:
                    shutil.rmtree(d_out, ignore_errors=True)

        # Free model scratch + HF cache before moving to next model
        for wd in work_dirs:
            shutil.rmtree(wd, ignore_errors=True)
        if hf_api is not None and first_out_dir and first_out_dir.is_dir():
            shutil.rmtree(first_out_dir, ignore_errors=True)
        shutil.rmtree(Path.home() / ".cache/huggingface/hub", ignore_errors=True)
        run(["df", "-h", "/content"], check=False)

    summary_path = WORKDIR / "fitq_colab_summary.json"
    summary_path.write_text(json.dumps({{"total_elapsed_s": round(time.time() - t0, 1), "runs": all_results}}, indent=2))
    print(f"\\nALL DONE in {{round((time.time() - t0)/60, 1)}} min -> {{summary_path}}", flush=True)


if __name__ == "__main__":
    main()
'''


def allocate_sm80_gpu(gpus: list[str], wait_minutes: float) -> tuple[str, str]:
    deadline = time.time() + max(0.0, wait_minutes * 60.0)
    attempt = 0
    while True:
        attempt += 1
        for gpu in gpus:
            sess = f"fitq-{gpu.lower()}"
            print(f"[{time.strftime('%H:%M:%S')}] Attempt {attempt}: requesting Colab {gpu} ({sess})...", flush=True)
            env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="1")
            res = subprocess.run(["colab", "new", "-s", sess, "--gpu", gpu], env=env)
            if res.returncode == 0:
                print(f"Allocated Colab session {sess} ({gpu})!", flush=True)
                return sess, gpu
            if time.time() >= deadline:
                raise RuntimeError(
                    f"Timed out after {wait_minutes:.1f} min waiting for Colab sm_80+ GPU ({', '.join(gpus)}). "
                    "Google Colab /tun/m/assign returned 503."
                )
            time.sleep(10)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run FITQ 2.0 edge-model quantization pipeline on a Colab sm_80+ GPU.")
    ap.add_argument(
        "--targets",
        nargs="+",
        default=["lfm3-1.7b", "nanbeige4.3-3b"],
        choices=[*TARGETS.keys(), "all"],
        help="Models to quantize (default: lfm3-1.7b nanbeige4.3-3b).",
    )
    ap.add_argument("--bpws", nargs="+", type=float, default=[4.0, 3.0], help="Bitrates to quantize (default: 4.0 3.0).")
    ap.add_argument("--gpus", nargs="+", default=["G4", "A100", "L4"], help="GPU preference order (default: G4 A100 L4).")
    ap.add_argument("--wait-minutes", type=float, default=30.0, help="Minutes to poll Colab for an sm_80+ GPU.")
    ap.add_argument("--session", default=None, help="Attach to an existing ready Colab session instead of creating one.")
    ap.add_argument("--keep-session", action="store_true", help="Do not stop the Colab session on exit.")
    ap.add_argument("--full-fisher", action="store_true", help="Disable --fast-conversion (use full Fisher + full beams).")
    ap.add_argument("--upload-private", action="store_true", help="Upload verified checkpoints to private HF repos.")
    ap.add_argument("--hf-namespace", default="CrowBe", help="HF Hub namespace for uploads (default: CrowBe).")
    ap.add_argument("--no-drafter", action="store_true", help="Skip speculative drafter conversion.")
    ap.add_argument("--print-remote-script", action="store_true", help="Print generated remote runner script and exit.")
    args = ap.parse_args()

    targets = list(TARGETS.keys()) if "all" in args.targets else args.targets
    remote_script = build_remote_script(
        targets,
        args.bpws,
        fast_conversion=not args.full_fisher,
        upload_private=args.upload_private,
        hf_namespace=args.hf_namespace,
        run_drafter=not args.no_drafter,
    )

    if args.print_remote_script:
        print(remote_script)
        return 0

    if not PATCH_PATH.is_file():
        print(f"ERROR: missing patch file {PATCH_PATH}", file=sys.stderr)
        return 1

    hf_token = os.environ.get("HF_TOKEN")
    if args.upload_private and not hf_token:
        tok_file = Path.home() / ".cache" / "huggingface" / "token"
        if tok_file.is_file():
            hf_token = tok_file.read_text(encoding="utf-8").strip()
        else:
            print("ERROR: --upload-private set but no HF_TOKEN or ~/.cache/huggingface/token found.", file=sys.stderr)
            return 1

    created_session = False
    if args.session:
        sess = args.session
    else:
        sess, _gpu = allocate_sm80_gpu(args.gpus, args.wait_minutes)
        created_session = True

    try:
        subprocess.run(["colab", "upload", "-s", sess, str(PATCH_PATH), "/content/fitq-edge-models.patch"], check=True)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(remote_script)
            local_script = Path(tf.name)
        try:
            subprocess.run(["colab", "upload", "-s", sess, str(local_script), "/content/run_fitq_batch.py"], check=True)
        finally:
            local_script.unlink(missing_ok=True)

        if hf_token:
            # Transfer token via temp 0600 file rather than command-line args
            with tempfile.NamedTemporaryFile("w", delete=False) as tok_tf:
                tok_tf.write(hf_token)
                tok_tmp = Path(tok_tf.name)
            try:
                tok_tmp.chmod(0o600)
                subprocess.run(["colab", "upload", "-s", sess, str(tok_tmp), "/tmp/.hf_tok"], check=True)
                subprocess.run(
                    [
                        "colab", "ssh", "-s", sess, "--", "bash", "-lc",
                        "mkdir -p ~/.cache/huggingface && mv /tmp/.hf_tok ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token",
                    ],
                    check=True,
                )
            finally:
                tok_tmp.unlink(missing_ok=True)

        subprocess.run(
            ["colab", "ssh", "-s", sess, "--", "python3", "-u", "/content/run_fitq_batch.py"],
            check=True,
        )

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        local_summary = RESULTS_DIR / f"fitq_colab_summary_{ts}.json"
        subprocess.run(
            ["colab", "download", "-s", sess, "/content/fitq_run/fitq_colab_summary.json", str(local_summary)],
            check=True,
        )
        print(f"\nSaved Colab summary locally -> {local_summary}", flush=True)
        return 0
    finally:
        if created_session and not args.keep_session:
            print(f"\nStopping Colab session '{sess}' to avoid leaking compute units...", flush=True)
            subprocess.run(["colab", "stop", "-s", sess], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
