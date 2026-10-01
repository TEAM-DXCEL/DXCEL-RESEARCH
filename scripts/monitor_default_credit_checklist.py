"""Mark only evidence-backed completed steps in the project Markdown checklist."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKLIST = ROOT / "김영석/DEFAULT_CREDIT_EXPERIMENT_CHECKLIST.md"
STATUS = ROOT / "results/default_credit_generator_suite_status.json"
LAUNCH = ROOT / "results/default_credit_generator_suite_launch.json"


def exists(relative: str) -> bool:
    return (ROOT / relative).is_file()


def status() -> dict:
    try:
        return json.loads(STATUS.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def evidence_flags(state: dict) -> dict[str, bool]:
    tabsyn_stage = state.get("stage") if state.get("model") == "tabsyn" else None
    tabdiff_stage = state.get("stage") if state.get("model") == "tabdiff" else None
    tabsyn_metadata = exists("results/tabsyn/default_credit/full/run_metadata.json")
    tabdiff_metadata = exists("results/tabdiff/default_credit/full/run_metadata.json")
    tabsyn_done = tabsyn_metadata and "\"end\"" in (ROOT / "results/tabsyn/default_credit/full/run_metadata.json").read_text()
    tabdiff_done = tabdiff_metadata and "\"end\"" in (ROOT / "results/tabdiff/default_credit/full/run_metadata.json").read_text()
    ts_vae = tabsyn_stage in {"diffusion_training", "sampling", "evaluation"} or tabsyn_done
    ts_diffusion = tabsyn_stage in {"sampling", "evaluation"} or tabsyn_done
    td_train = tabdiff_stage in {"sampling_and_official_internal_diagnostics", "evaluation"} or tabdiff_done
    return {
        "VAE 학습 정상 종료 및 checkpoint/Train latent 확인.": ts_vae and exists("TabSyn/tabsyn/vae/ckpt/default_credit_tabsyn/train_z.npy"),
        "공식 diffusion 학습 종료 및 train-loss 최저 `model.pt` 확인.": ts_diffusion and exists("TabSyn/tabsyn/ckpt/default_credit_tabsyn/model.pt"),
        "공식 checkpoint로 24,300행 생성.": exists("data/synthetic/default_credit/tabsyn_main_24300.csv") and exists("results/tabsyn/default_credit/full/integrity.json"),
        "shape / NaN / Inf / invalid category / target / duplicate / Real Train exact match 검증.": exists("results/tabsyn/default_credit/full/integrity.json"),
        "Fidelity (KS·Wasserstein·JSD·dependency·wNMIS·SDMetrics·C2ST target 포함/제외).": exists("results/fidelity/default_credit/tabsyn_main/summary.json"),
        "Utility (고정 XGBoost TRTR/TSTR, External Real Test 최종 평가만 사용).": exists("results/utility/default_credit/tabsyn_main/summary.json"),
        "Privacy (Exact Match·DCR Overfitting·MIA; External Test는 전용 holdout이 아님을 명시).": exists("results/privacy/default_credit/tabsyn_main/summary.json"),
        "TabSyn 작업 종료 후 단일 GPU에서 공식 8,000-step full training 시작.": tabdiff_stage is not None or tabdiff_done,
        "공식 best EMA checkpoint 확인(EMA train loss 기준; final non-EMA 사용 금지).": td_train and bool(list((ROOT / "TabDiff/tabdiff/ckpt/default_credit_main/default_credit_main_baseline").glob("best_ema_model_*.pt"))),
        "best EMA로 24,300행 생성. 공식 mode=test의 추가 내부 진단은 최종 연구 평가와 구분.": exists("data/synthetic/default_credit/tabdiff_main_24300.csv") and exists("results/tabdiff/default_credit/full/integrity.json"),
        "동일 무결성·Fidelity·Utility·Privacy 평가 완료.": all(exists(f"results/{kind}/default_credit/tabdiff_main/summary.json") for kind in ("fidelity", "utility", "privacy")) and exists("results/tabdiff/default_credit/full/integrity.json"),
    }


def update(state: dict) -> None:
    before = CHECKLIST.read_text()
    after = before
    for prefix, complete in evidence_flags(state).items():
        if complete:
            after = after.replace(f"- [ ] {prefix}", f"- [x] {prefix}", 1)
    if after != before:
        lines = after.splitlines()
        lines[2] = f"최종 확인: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. `[x]`는 실제 산출물 또는 실행 기록을 확인한 항목만 표시한다."
        temporary = CHECKLIST.with_suffix(".md.tmp")
        temporary.write_text("\n".join(lines) + "\n")
        os.replace(temporary, CHECKLIST)
        print(f"Updated {CHECKLIST} at {datetime.now(timezone.utc).isoformat()}", flush=True)


def main() -> None:
    launch = json.loads(LAUNCH.read_text())
    pid = int(launch["pid"])
    for _ in range(60 * 72):  # at most 72 hours, polling once a minute
        current = status()
        update(current)
        if current.get("stage") == "finished":
            return
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print("Suite process ended without finished status; stopping checklist monitor.", flush=True)
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
