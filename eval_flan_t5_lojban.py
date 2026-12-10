"""Deterministic evaluation, camxes.js validation, and reporting for Flan-T5-small Lojban."""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from train_flan_t5_lojban import (
    CONFIG,
    EN_LEXICAL_PREFIX,
    EN_SENTENCE_PREFIX,
    JBO_LEXICAL_PREFIX,
    JBO_SENTENCE_PREFIX,
    build_default_config,
    load_unified_dataset,
)

LOJBAN_SINGLE_WORD_RE = re.compile(r"^\.?[a-z']+\.?$")

DEFAULT_10_SMOKE_PROMPTS: list[tuple[str, str]] = [
    ("en2jbo", "The small computer thinks in Lojban."),
    ("en2jbo", "I am learning Lojban because I have a good idea."),
    ("en2jbo", "Three plus five equals eight, so we need two more."),
    ("en2jbo", "The hungry dog ran quickly toward the house."),
    ("en2jbo", "Please tell me where the library is located."),
    ("jbo2en", ".i mi tadni la .lojban. ki'u lo nu mi pu finti lo xamgu sampla"),
    ("jbo2en", "lo gerku cu sutra bajra fa'a lo zdani"),
    ("jbo2en", "xu do djuno lo du'u ma kau klama"),
    ("jbo2en", "mi nelci lo nu citka lo plise"),
    ("jbo2en", "pa su'i re du ci"),
]


def validate_lojban_batch(
    sentences: list[str], config: dict[str, Any] = CONFIG, batch_size: int = 350
) -> list[bool]:
    """Validate Lojban strings via camxes.js + camxes_preproc.js."""
    if not sentences:
        return []
    node_bin = config.get("node_bin")
    ilmentufa_dir = config.get("ilmentufa_dir")
    if not node_bin or not ilmentufa_dir:
        raise FileNotFoundError("Node.js or ilmentufa/camxes.js not available for grammaticality evaluation.")

    js_code = (
        "const fs=require('fs'), path=require('path');"
        "const base=path.resolve(process.argv[1]);"
        "const camxes=require(path.join(base,'camxes.js'));"
        "const preproc=require(path.join(base,'camxes_preproc.js'));"
        "const inputs=JSON.parse(fs.readFileSync(0,'utf8'));"
        "const res=inputs.map(s=>{if(typeof s!=='string'||!s.trim())return false;"
        "try{camxes.parse(preproc.preprocessing(s));return true;}catch(e){return false;}});"
        "console.log(JSON.stringify(res));"
    )
    flags: list[bool] = []
    for i in range(0, len(sentences), batch_size):
        chunk = sentences[i : i + batch_size]
        proc = subprocess.run(
            [str(node_bin), "-e", js_code, str(ilmentufa_dir)],
            input=json.dumps(chunk),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        flags.extend(json.loads(proc.stdout.strip()))
    return flags


def generate_batch_predictions(
    mdl: Any,
    tok: Any,
    inputs_list: list[str],
    max_length: int = 256,
    max_new_tokens: int | None = None,
    num_beams: int = 1,
    batch_size: int = 32,
) -> list[str]:
    """Generate greedy or beam-search predictions in batches."""
    if not inputs_list:
        return []
    device = next(mdl.parameters()).device
    mdl.eval()
    gen_tokens = max_new_tokens or max_length
    preds: list[str] = []
    for i in range(0, len(inputs_list), batch_size):
        chunk = inputs_list[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        with torch.no_grad():
            out = mdl.generate(**enc, max_new_tokens=gen_tokens, num_beams=num_beams)
        preds.extend(tok.batch_decode(out, skip_special_tokens=True))
    return preds


def _compute_text_metrics(preds: list[str], refs: list[str]) -> dict[str, Any]:
    if not preds:
        return {"n": 0, "chrf++": 0.0, "sacrebleu": 0.0}
    chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2)
    bleu = sacrebleu.corpus_bleu(preds, [refs])
    return {
        "n": len(preds),
        "chrf++": round(float(chrf.score), 2),
        "sacrebleu": round(float(bleu.score), 2),
    }


def _classify_prompt_task(input_text: str, direction: str) -> str:
    if input_text.startswith(EN_LEXICAL_PREFIX) or input_text.startswith(JBO_LEXICAL_PREFIX):
        return "lexical"
    if input_text.startswith(EN_SENTENCE_PREFIX) or input_text.startswith(JBO_SENTENCE_PREFIX):
        return "sentence"
    return "lexical" if direction not in {"en2jbo", "jbo2en"} else "sentence"


def evaluate_model(
    mdl: Any,
    tok: Any,
    test_ds: Any,
    config: dict[str, Any] = CONFIG,
    ungrammatical_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate test split by direction, tier, sentence camxes.js pass rate, and lexical checks."""
    rows = list(test_ds)
    gen_tokens = int(config.get("eval_max_new_tokens") or (32 if config.get("smoke_test") else config["max_length"]))
    preds = generate_batch_predictions(
        mdl,
        tok,
        [r["input_text"] for r in rows],
        max_length=int(config["max_length"]),
        max_new_tokens=gen_tokens,
        num_beams=1,
        batch_size=max(2, int(config["batch_size"])),
    )

    by_direction: dict[str, tuple[list[str], list[str]]] = collections.defaultdict(lambda: ([], []))
    by_tier: dict[str, tuple[list[str], list[str]]] = collections.defaultdict(lambda: ([], []))
    by_task: dict[str, tuple[list[str], list[str]]] = collections.defaultdict(lambda: ([], []))

    en2jbo_sentence_items: list[tuple[int, dict[str, Any], str]] = []
    en2jbo_lexical_items: list[tuple[int, dict[str, Any], str]] = []

    for idx, (row, pred) in enumerate(zip(rows, preds)):
        direction = str(row.get("direction", "unknown"))
        tier = str(row.get("tier", "unknown"))
        task_kind = _classify_prompt_task(str(row["input_text"]), direction)

        by_direction[direction][0].append(pred)
        by_direction[direction][1].append(row["target_text"])
        by_tier[tier][0].append(pred)
        by_tier[tier][1].append(row["target_text"])
        by_task[f"{direction}:{task_kind}"][0].append(pred)
        by_task[f"{direction}:{task_kind}"][1].append(row["target_text"])

        if row["input_text"].startswith(EN_LEXICAL_PREFIX) or direction == "en2jbo_lex":
            en2jbo_lexical_items.append((idx, row, pred))
        elif direction == "en2jbo":
            en2jbo_sentence_items.append((idx, row, pred))

    report: dict[str, Any] = {
        "total_test_rows": len(rows),
        "overall": _compute_text_metrics(preds, [r["target_text"] for r in rows]),
        "by_direction": {},
        "by_tier": {},
        "by_task": {},
        "camxes_sentences": {},
        "lexical_en2jbo": {},
        "ungrammatical_count": 0,
    }

    print("=== Evaluation by Direction ===")
    for d, (pr, rf) in sorted(by_direction.items()):
        m = _compute_text_metrics(pr, rf)
        report["by_direction"][d] = m
        print(f"  {d:<12} n={m['n']:<5} chrF++={m['chrf++']:<7} sacreBLEU={m['sacrebleu']}")

    print("=== Evaluation by Tier ===")
    for t, (pr, rf) in sorted(by_tier.items()):
        m = _compute_text_metrics(pr, rf)
        report["by_tier"][t] = m
        print(f"  {t:<18} n={m['n']:<5} chrF++={m['chrf++']:<7} sacreBLEU={m['sacrebleu']}")

    for tk, (pr, rf) in sorted(by_task.items()):
        report["by_task"][tk] = _compute_text_metrics(pr, rf)

    # Full-sentence camxes.js grammaticality KPI (primary syntax metric)
    has_camxes = bool(config.get("node_bin") and config.get("ilmentufa_dir"))
    ungrammatical_records: list[dict[str, Any]] = []

    if has_camxes and en2jbo_sentence_items:
        camxes_cap = int(config.get("eval_camxes_sample", 0) or 0)
        sent_sub = en2jbo_sentence_items[:camxes_cap] if camxes_cap > 0 else en2jbo_sentence_items
        greedy_flags = validate_lojban_batch([p for _, _, p in sent_sub], config=config)
        greedy_ok = sum(1 for ok in greedy_flags if ok)

        for (idx, row, pred), ok in zip(sent_sub, greedy_flags):
            if not ok:
                ungrammatical_records.append(
                    {
                        "index": idx,
                        "direction": row.get("direction", "en2jbo"),
                        "tier": row.get("tier", "unknown"),
                        "source": row.get("source", "unknown"),
                        "input_text": row["input_text"],
                        "prediction": pred,
                        "target_text": row["target_text"],
                    }
                )

        rerank_cap = int(config.get("eval_rerank_sample", 0) or 0)
        rerank_sub = sent_sub[:rerank_cap] if rerank_cap > 0 else []
        rerank_ok = 0
        if rerank_sub:
            device = next(mdl.parameters()).device
            for _, row, _ in rerank_sub:
                enc = tok(
                    row["input_text"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=int(config["max_length"]),
                ).to(device)
                with torch.no_grad():
                    out = mdl.generate(
                        **enc,
                        max_new_tokens=gen_tokens,
                        num_beams=5,
                        num_return_sequences=5,
                        early_stopping=True,
                    )
                cands = tok.batch_decode(out, skip_special_tokens=True)
                if any(validate_lojban_batch(cands, config=config)):
                    rerank_ok += 1

        n_sent = len(sent_sub)
        report["camxes_sentences"] = {
            "n": n_sent,
            "greedy_valid": greedy_ok,
            "greedy_pass_rate": round(100.0 * greedy_ok / n_sent, 2),
            "rerank5_n": len(rerank_sub),
            "rerank5_valid": rerank_ok,
            "rerank5_pass_rate": round(100.0 * rerank_ok / len(rerank_sub), 2) if rerank_sub else None,
        }
        print(f"=== camxes.js Full-Sentence Grammaticality (en2jbo, n={n_sent}) ===")
        print(f"  Greedy (1-beam):   {greedy_ok}/{n_sent} ({report['camxes_sentences']['greedy_pass_rate']:.2f}%)")
        if rerank_sub:
            print(
                f"  Reranked (5-beam): {rerank_ok}/{len(rerank_sub)} "
                f"({report['camxes_sentences']['rerank5_pass_rate']:.2f}%)"
            )

    # Write eval_ungrammatical.jsonl whenever path is provided (truncate cleanly even if 0 failures)
    if ungrammatical_path is not None:
        ungrammatical_path = Path(ungrammatical_path)
        ungrammatical_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ungrammatical_path, "w", encoding="utf-8") as f:
            for rec in ungrammatical_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        report["ungrammatical_count"] = len(ungrammatical_records)
        print(f"Saved {len(ungrammatical_records)} camxes.js failures to {ungrammatical_path}")

    # Separate lexical item evaluation (Lojban word for: )
    if en2jbo_lexical_items:
        lex_preds = [p for _, _, p in en2jbo_lexical_items]
        lex_refs = [r["target_text"] for _, r, _ in en2jbo_lexical_items]
        exact_ok = sum(
            1 for p, ref in zip(lex_preds, lex_refs) if p.strip().lower() == ref.strip().lower()
        )
        camxes_lex_flags = (
            validate_lojban_batch(lex_preds, config=config) if has_camxes else [False] * len(lex_preds)
        )
        morph_and_parse_ok = sum(
            1
            for p, ok in zip(lex_preds, camxes_lex_flags)
            if ok and bool(LOJBAN_SINGLE_WORD_RE.match(p.strip().lower()))
        )
        n_lex = len(en2jbo_lexical_items)
        report["lexical_en2jbo"] = {
            "n": n_lex,
            "exact_match": exact_ok,
            "exact_match_rate": round(100.0 * exact_ok / n_lex, 2),
            "valid_lojban_word": morph_and_parse_ok,
            "valid_lojban_word_rate": round(100.0 * morph_and_parse_ok / n_lex, 2),
        }
        print(
            f"=== Lexical Items (Lojban word for:, n={n_lex}) ===\n"
            f"  Exact match: {exact_ok}/{n_lex} ({report['lexical_en2jbo']['exact_match_rate']:.2f}%) | "
            f"Valid morphology+parse: {morph_and_parse_ok}/{n_lex}"
        )
    else:
        report["lexical_en2jbo"] = {
            "n": 0,
            "exact_match": 0,
            "exact_match_rate": None,
            "valid_lojban_word": 0,
            "valid_lojban_word_rate": None,
        }

    return report


def translate_en_to_jbo(
    mdl: Any, tok: Any, english_text: str, config: dict[str, Any] = CONFIG, num_beams: int = 5
) -> tuple[str, bool, int]:
    """Translate English -> Lojban using beam search + optional camxes.js reranking."""
    device = next(mdl.parameters()).device
    gen_tokens = int(config.get("eval_max_new_tokens") or (32 if config.get("smoke_test") else config["max_length"]))
    prompt = f"{EN_SENTENCE_PREFIX}{english_text}"
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=int(config["max_length"])).to(device)
    with torch.no_grad():
        out = mdl.generate(
            **enc,
            max_new_tokens=gen_tokens,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            early_stopping=True,
        )
    cands = tok.batch_decode(out, skip_special_tokens=True)
    if config.get("node_bin") and config.get("ilmentufa_dir"):
        flags = validate_lojban_batch(cands, config=config)
        for rank, (cand, ok) in enumerate(zip(cands, flags), start=1):
            if ok:
                return cand, True, rank
    return cands[0], False, 0


def translate_jbo_to_en(
    mdl: Any, tok: Any, lojban_text: str, config: dict[str, Any] = CONFIG, num_beams: int = 5
) -> str:
    """Translate Lojban -> English using beam search."""
    device = next(mdl.parameters()).device
    gen_tokens = int(config.get("eval_max_new_tokens") or (32 if config.get("smoke_test") else config["max_length"]))
    prompt = f"{JBO_SENTENCE_PREFIX}{lojban_text}"
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=int(config["max_length"])).to(device)
    with torch.no_grad():
        out = mdl.generate(
            **enc,
            max_new_tokens=gen_tokens,
            num_beams=num_beams,
            early_stopping=True,
        )
    return tok.decode(out[0], skip_special_tokens=True)


def run_inference_smoke_test(
    mdl: Any,
    tok: Any,
    config: dict[str, Any] = CONFIG,
    prompts: list[tuple[str, str]] | None = None,
    num_beams: int = 5,
) -> list[dict[str, Any]]:
    """Run 10 unseen English/Lojban inference prompts using the saved artifact."""
    prompt_list = prompts or DEFAULT_10_SMOKE_PROMPTS
    results: list[dict[str, Any]] = []
    print(f"=== {len(prompt_list)}-Prompt Inference Smoke Test ===")
    for direction, text in prompt_list:
        if direction == "en2jbo":
            out_txt, is_ok, rank = translate_en_to_jbo(mdl, tok, text, config=config, num_beams=num_beams)
            results.append(
                {
                    "direction": direction,
                    "input": text,
                    "output": out_txt,
                    "camxes_valid": is_ok,
                    "beam_rank": rank,
                }
            )
            status = f"VALID #{rank}" if is_ok else "INVALID"
            print(f"  [en2jbo] {text} -> {out_txt!r} [{status}]")
        else:
            out_txt = translate_jbo_to_en(mdl, tok, text, config=config, num_beams=num_beams)
            results.append(
                {
                    "direction": direction,
                    "input": text,
                    "output": out_txt,
                    "camxes_valid": None,
                    "beam_rank": None,
                }
            )
            print(f"  [jbo2en] {text} -> {out_txt!r}")
    return results


def _fmt_num(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.2f}"
    return str(val)


def write_eval_report(
    report_path: Path,
    eval_report: dict[str, Any],
    smoke_prompts: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
    artifact_dir: Path | None = None,
    ungrammatical_path: Path | None = None,
) -> Path:
    """Write structured EVAL_REPORT.md with metrics, hyperparameters, and smoke outputs."""
    meta = run_metadata or {}
    is_smoke = bool(meta.get("smoke_test", False))
    mode_label = (
        "SMOKE TEST (Local CPU Verification — replace after full Kaggle/Colab GPU run)"
        if is_smoke
        else "FULL EVALUATION"
    )
    split_counts = meta.get("split_counts", {})
    tok_stats = meta.get("token_length_stats", {})
    camxes_sent = eval_report.get("camxes_sentences", {})
    lex_eval = eval_report.get("lexical_en2jbo", {})

    lines: list[str] = [
        "# Flan-T5-small Lojban v2 Evaluation Report",
        "",
        f"> **Run Mode:** {mode_label}",
        f"> **Artifact Directory:** `{artifact_dir or 'artifacts/flan-t5-small-lojban-v2'}`",
        "",
        "## 1. Training Configuration & Dataset Summary",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Base Model | `{meta.get('model_name', 'google/flan-t5-small')}` |",
        f"| Extended Vocab Size | `{meta.get('vocab_size', 'N/A')}` |",
        f"| Seed | `{meta.get('seed', 42)}` |",
        f"| Precision | `{meta.get('precision', 'N/A')}` (`fp16=False`) |",
        f"| Max Sequence Length | `{meta.get('max_length', 256)}` |",
        f"| Batch Size × Grad Accum | `{meta.get('batch_size', 'N/A')}` × `{meta.get('gradient_accumulation_steps', 'N/A')}` = `{meta.get('effective_batch_size', 'N/A')}` |",
        f"| Stage 1 (Emb/Head Warmup) | `lr={meta.get('stage1_lr', 'N/A')}`, `epochs={meta.get('stage1_epochs', 'N/A')}`, `warmup_steps={meta.get('stage1_warmup_steps', 'N/A')}`, `loss={meta.get('stage1_train_loss', 'N/A')}` |",
        f"| Stage 2 (Full Fine-Tune) | `lr={meta.get('stage2_lr', 'N/A')}`, `epochs={meta.get('stage2_epochs', 'N/A')}`, `warmup_steps={meta.get('stage2_warmup_steps', 'N/A')}`, `patience={meta.get('early_stopping_patience', 'N/A')}`, `loss={meta.get('stage2_train_loss', 'N/A')}` |",
        f"| Split Row Counts | `train={split_counts.get('train', 'N/A')}`, `validation={split_counts.get('validation', 'N/A')}`, `test={eval_report.get('total_test_rows', split_counts.get('test', 'N/A'))}` |",
        "",
    ]

    if tok_stats:
        lines.extend(
            [
                "### Token Length Percentiles (Pre-Truncation)",
                "",
                "| Split | Measured | Source p95 / p99 / max | Target p95 / p99 / max | Over Cap |",
                "|---|---:|---|---|---:|",
            ]
        )
        for sp in ["train", "validation", "test"]:
            if sp in tok_stats:
                s = tok_stats[sp]
                lines.append(
                    f"| `{sp}` | {s['n_measured']:,} | {s['source_p95']} / {s['source_p99']} / {s['source_max']} | "
                    f"{s['target_p95']} / {s['target_p99']} / {s['target_max']} | "
                    f"src={s['source_over_cap']}, tgt={s['target_over_cap']} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 2. Evaluation by Translation Direction (`test` split)",
            "",
            "| Direction | Rows | chrF++ | sacreBLEU |",
            "|---|---:|---:|---:|",
        ]
    )
    for d, m in sorted(eval_report.get("by_direction", {}).items()):
        lines.append(f"| `{d}` | {m['n']:,} | {_fmt_num(m['chrf++'])} | {_fmt_num(m['sacrebleu'])} |")
    lines.append("")

    lines.extend(
        [
            "## 3. Evaluation by Curriculum Tier",
            "",
            "| Tier | Rows | chrF++ | sacreBLEU |",
            "|---|---:|---:|---:|",
        ]
    )
    for t, m in sorted(eval_report.get("by_tier", {}).items()):
        lines.append(f"| `{t}` | {m['n']:,} | {_fmt_num(m['chrf++'])} | {_fmt_num(m['sacrebleu'])} |")
    lines.append("")

    lines.extend(
        [
            "## 4. `camxes.js` Grammaticality & Lexical Evaluation (`en2jbo`)",
            "",
            "### Full Sentences (`translate English to Lojban: ` — Primary Grammaticality KPI)",
            "",
        ]
    )
    if camxes_sent:
        lines.extend(
            [
                f"- **Greedy (1-beam) Pass Rate:** `{camxes_sent.get('greedy_valid', 0)}/{camxes_sent.get('n', 0)}` (**{_fmt_num(camxes_sent.get('greedy_pass_rate'))}%**)",
                f"- **Reranked (5-beam) Pass Rate:** `{camxes_sent.get('rerank5_valid', 0)}/{camxes_sent.get('rerank5_n', 0)}` (**{_fmt_num(camxes_sent.get('rerank5_pass_rate'))}%**)",
                f"- **Rejected Predictions Dumped:** `{eval_report.get('ungrammatical_count', 0)}` rows written to `{ungrammatical_path or 'eval_ungrammatical.jsonl'}`",
            ]
        )
    else:
        lines.append("- `camxes.js` sentence validation skipped or no full-sentence `en2jbo` rows evaluated.")

    lines.extend(
        [
            "",
            "### Lexical Items (`Lojban word for: ` — Evaluated Separately)",
            "",
        ]
    )
    if lex_eval.get("n", 0) > 0:
        lines.extend(
            [
                f"- **Lexical Rows:** `{lex_eval['n']}`",
                f"- **Exact Match Rate:** `{lex_eval['exact_match']}/{lex_eval['n']}` (**{_fmt_num(lex_eval['exact_match_rate'])}%**)",
                f"- **Valid Morphology + `camxes.js` Parse:** `{lex_eval['valid_lojban_word']}/{lex_eval['n']}` (**{_fmt_num(lex_eval['valid_lojban_word_rate'])}%**)",
            ]
        )
    else:
        lines.append(
            "- `test` split contains `0` `Lojban word for:` rows (bare single-word lexical rows live in `train` under `Lojban word for:` / `define Lojban word:`, while `test` `tier_0_lexical` contains short phrase/sentence rows)."
        )

    lines.extend(
        [
            "",
            f"## 5. {len(smoke_prompts)}-Prompt Inference Smoke Test",
            "",
            "| # | Direction | Input | Output | `camxes.js` |",
            "|---:|---|---|---|---|",
        ]
    )
    for idx, item in enumerate(smoke_prompts, start=1):
        in_esc = item["input"].replace("|", "\\|")
        out_esc = item["output"].replace("|", "\\|")
        if item["camxes_valid"] is None:
            camxes_col = "N/A (jbo2en)"
        elif item["camxes_valid"]:
            camxes_col = f"VALID (beam #{item['beam_rank']})"
        else:
            camxes_col = "INVALID"
        lines.append(f"| {idx} | `{item['direction']}` | {in_esc} | {out_esc} | {camxes_col} |")
    lines.append("")

    report_path = Path(report_path)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote evaluation report to {report_path}")
    return report_path


def run_evaluation_pipeline(
    config: dict[str, Any] = CONFIG,
    model_dir: Path | None = None,
    report_path: Path | None = None,
    ungrammatical_path: Path | None = None,
) -> dict[str, Any]:
    """Load saved artifact directory, evaluate test split, dump errors, and write EVAL_REPORT.md."""
    base_dir = Path(config["base_dir"])
    artifact_dir = Path(model_dir or config["final_dir"])
    report_out = Path(report_path or (base_dir / "EVAL_REPORT.md"))
    err_out = Path(ungrammatical_path or (base_dir / "eval_ungrammatical.jsonl"))

    ds = load_unified_dataset(config, check_leakage=False)
    tok = AutoTokenizer.from_pretrained(str(artifact_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdl = AutoModelForSeq2SeqLM.from_pretrained(str(artifact_dir)).to(device)

    meta_path = artifact_dir / "run_metadata.json"
    run_metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if "smoke_test" not in run_metadata:
        run_metadata["smoke_test"] = bool(config.get("smoke_test"))

    eval_report = evaluate_model(mdl, tok, ds["test"], config=config, ungrammatical_path=err_out)
    smoke_prompts = run_inference_smoke_test(mdl, tok, config=config, num_beams=5)
    write_eval_report(
        report_path=report_out,
        eval_report=eval_report,
        smoke_prompts=smoke_prompts,
        run_metadata=run_metadata,
        artifact_dir=artifact_dir,
        ungrammatical_path=err_out,
    )
    return {"eval_report": eval_report, "smoke_prompts": smoke_prompts, "report_path": str(report_out)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Flan-T5-small v2 Lojban model and write EVAL_REPORT.md.")
    parser.add_argument("--smoke-test", action="store_true", help="Evaluate on balanced smoke test slice.")
    parser.add_argument("--smoke-eval-rows", type=int, default=32)
    parser.add_argument("--data-source", choices=["hf", "local_parquet"], default=None)
    parser.add_argument("--local-parquet-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--ungrammatical-path", type=Path, default=None)
    parser.add_argument("--camxes-limit", type=int, default=None, help="0 = validate all full-sentence en2jbo rows.")
    parser.add_argument("--rerank-sample", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.smoke_test:
        os.environ["T5_SMOKE_TEST"] = "1"
    cfg = build_default_config()
    if args.smoke_test:
        cfg["smoke_test"] = True
        cfg["smoke_eval_rows"] = args.smoke_eval_rows
        cfg["batch_size"] = 4
    if args.data_source:
        cfg["data_source"] = args.data_source
    if args.local_parquet_dir:
        cfg["local_parquet_dir"] = args.local_parquet_dir
    if args.camxes_limit is not None:
        cfg["eval_camxes_sample"] = args.camxes_limit
    if args.rerank_sample is not None:
        cfg["eval_rerank_sample"] = args.rerank_sample
    return run_evaluation_pipeline(
        config=cfg,
        model_dir=args.model_dir,
        report_path=args.report_path,
        ungrammatical_path=args.ungrammatical_path,
    )


if __name__ == "__main__":
    main()
