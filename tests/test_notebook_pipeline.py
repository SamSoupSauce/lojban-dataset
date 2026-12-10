import json
from pathlib import Path
import nbformat as nbf
import pytest


@pytest.fixture(scope="module")
def nb_ns():
    """Load all function/class definitions from Notebook.ipynb into an isolated namespace."""
    nb = nbf.read("Notebook.ipynb", as_version=4)
    ns = {"_DEFINITIONS_ONLY": True}
    for cell in nb.cells:
        if cell.cell_type == "code":
            exec(compile(cell.source, "<Notebook.ipynb>", "exec"), ns)
    return ns


def test_schema_and_token_cap(nb_ns):
    validate = nb_ns["validate_record_schema"]
    ok, cleaned, reason, _ = validate(
        {"id": 10, "category": "math_arithmetic", "en": "Two plus two equals four.", "jbo": "li re su'i re du li vo"}
    )
    assert ok and reason == "ok"
    assert cleaned == {"id": 10, "category": "math_arithmetic", "en": "Two plus two equals four.", "jbo": "li re su'i re du li vo"}

    ok_bad, _, reason_bad, _ = validate({"category": "math_arithmetic", "en": "", "jbo": "li re"})
    assert not ok_bad and reason_bad == "schema_invalid"

    ok_cat, _, reason_cat, _ = validate({"category": "nonexistent_cat", "en": "hi", "jbo": "coi"})
    assert not ok_cat and reason_cat == "schema_invalid"

    ok_diff, cleaned_diff, reason_diff, _ = validate(
        {"id": 11, "category": "math_arithmetic", "difficulty": "medium", "en": "Two plus two equals four.", "jbo": "li re su'i re du li vo"}
    )
    assert ok_diff and reason_diff == "ok" and cleaned_diff["difficulty"] == "medium"

    ok_bad_diff, _, reason_bad_diff, _ = validate(
        {"category": "math_arithmetic", "difficulty": "extreme", "en": "Two plus two equals four.", "jbo": "li re su'i re du li vo"}
    )
    assert not ok_bad_diff and reason_bad_diff == "schema_invalid"

    long_en = " ".join(["word"] * 300)
    ok_len, _, reason_len, _ = validate({"category": "logic", "en": long_en, "jbo": "ko'a jetnu"}, max_t5_tokens=256)
    assert not ok_len and reason_len == "token_cap_exceeded"


def test_dedupe_exact_near_and_idempotent(nb_ns):
    run_dedupe = nb_ns["run_dedupe_pass"]
    rows = [
        {"id": 1, "category": "formal_logic", "en": "Every element in set A is positive and bounded.", "jbo": "ro da poi cmima ko'a cu drani"},
        {"id": 2, "category": "formal_logic", "en": "  every element in set A is positive and bounded. ", "jbo": "ro da cu jetnu"},  # exact EN
        {"id": 3, "category": "formal_logic", "en": "Completely different English text about numbers.", "jbo": "RO DA poi cmima ko'a cu drani"},  # exact JBO
        {"id": 4, "category": "math_arithmetic", "en": "Alpha beta gamma delta epsilon zeta eta theta iota kappa.", "jbo": "li pa su'i re du li ci .i li ci su'i vo du li ze"},
        {"id": 5, "category": "math_arithmetic", "en": "Alpha beta gamma delta epsilon zeta eta theta iota lambda.", "jbo": "li pa su'i mu du li xa .i li xa su'i ze du li paci"},  # near-dup EN (>=0.85? wait: 10 words = 8 trigrams, 7 shared / 9 union = 0.777, let's test 14 words -> 11/13=0.846 -> 16 words -> 13/15=0.867)
    ]
    rows[4]["en"] = "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen."
    rows.append({
        "id": 6,
        "category": "math_arithmetic",
        "en": "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen seventeen.",
        "jbo": "li re su'i ci du li mu .i li mu su'i pa du li xa",
    })
    kept, removed, _ = run_dedupe(rows, phase="test", ngram_n=3, jaccard_threshold=0.85)
    kept_ids = [r["id"] for r in kept]
    assert kept_ids == [1, 4, 5]
    reasons = {r["record"]["id"]: r["reason"] for r in removed}
    assert reasons == {2: "exact", 3: "exact", 6: "near_dup"}

    # Idempotency check
    kept2, removed2, _ = run_dedupe(kept, phase="test_repeat", ngram_n=3, jaccard_threshold=0.85)
    assert kept2 == kept
    assert removed2 == []


def test_camxes_analyze_batch_live(nb_ns):
    camxes_batch = nb_ns["camxes_analyze_batch"]
    res = camxes_batch([
        "lo selru'a po'u ko'a cu nibli ko'e .i ku'i ko'e toljetnu",
        "ganai lo nu ko'a jetnu kei cu nibli lo nu ko'e jetnu kei gi je ko'a jetnu gi ko'e selnibli",
    ])
    assert len(res) == 2
    assert res[0]["valid"] is True
    assert "nibli" in res[0]["gismu"]
    assert "toljetnu" in res[0]["lujvo"]
    assert "selru'a" in res[0]["lujvo"]
    assert "lo" in res[0]["cmavo"]
    # Ensure no AST node tag leakage
    assert all(not g.startswith("consonant") for g in res[0]["gismu"])
    assert res[1]["valid"] is False
    assert res[1]["error"]


def test_process_candidate_batch_gates_and_checkpointing(nb_ns, tmp_path):
    DedupeIndex = nb_ns["DedupeIndex"]
    process_batch = nb_ns["process_candidate_batch"]
    load_tolerant = nb_ns["load_jsonl_tolerant"]

    idx = DedupeIndex(ngram_n=3, jaccard_threshold=0.85)
    seed_row = {"id": 1, "category": "formal_logic", "en": "Every integer divisible by four is even.", "jbo": "ro namcu poi se dilcu li vo cu re se dilcu"}
    idx.add(seed_row)

    clean_path = tmp_path / "clean.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"

    candidates = [
        {"category": "math_arithmetic", "en": "Three times five equals fifteen.", "jbo": "li ci pi'i mu du li pamu"},  # valid
        {"category": "math_arithmetic", "en": "", "jbo": "li pa du li pa"},  # schema_invalid
        {"category": "logic", "en": "x " * 300, "jbo": "ko'a jetnu"},  # token_cap_exceeded
        {"category": "formal_logic", "en": "Invalid Lojban grammar.", "jbo": "ganai ko'a jetnu gi je ko'e gi ko'i"},  # camxes_syntax_error
        {"category": "formal_logic", "en": "Every integer divisible by four is even.", "jbo": "li re su'i re du li vo"},  # exact_dup
        {"category": "math_arithmetic", "en": "Three times five equals fifteen.", "jbo": "li ci pi'i mu du li pamu"},  # intra-batch dup!
    ]

    acc, rej, next_id = process_batch(candidates, idx, next_id=2, clean_path=clean_path, rejected_path=rejected_path)
    assert len(acc) == 1
    assert acc[0]["id"] == 2
    assert next_id == 3
    assert [r["reason"] for r in rej] == [
        "schema_invalid",
        "token_cap_exceeded",
        "camxes_syntax_error",
        "exact_dup",
        "exact_dup",
    ]
    assert len(load_tolerant(clean_path)) == 1
    assert len(load_tolerant(rejected_path)) == 5


def test_quota_and_diversity_audit(nb_ns):
    compute_alloc = nb_ns["compute_quota_allocation"]
    compute_audit = nb_ns["compute_diversity_audit"]

    rows = [{"id": i, "category": "formal_logic", "en": f"Logic {i}", "jbo": "ko'a jetnu"} for i in range(100)]
    alloc = compute_alloc(rows, batch_size=25, target_total=4000)
    assert sum(alloc.values()) == 25
    assert alloc["math"] > 0 and alloc["coding"] > 0

    fake_analyses = [{"valid": True, "gismu": ["jetnu", "nibli"]} for _ in range(10)]
    audit = compute_audit(rows[:10], analyses_window=fake_analyses, overuse_threshold=0.08, seed=42)
    assert any(g == "jetnu" for g, _, _ in audit["avoid_gismu"])
    assert any(op == "ko'a jetnu" for op, _, _ in audit["avoid_openings"])
    assert len(audit["sample_rows"]) == 5


def test_stratified_eval_split_zero_overlap(nb_ns):
    split_fn = nb_ns["build_stratified_eval_split"]
    rows = []
    idx = 1
    for cat in ["formal_logic", "math_arithmetic", "code_debugging"]:
        for diff in ["easy", "medium", "hard"]:
            for k in range(10):
                rows.append({"id": idx, "category": cat, "difficulty": diff, "en": f"{cat} {diff} sample {k}", "jbo": f"li {idx} du li {idx}"})
                idx += 1
    train_rows, eval_rows = split_fn(rows, eval_fraction=0.10, eval_max_rows=400, seed=42)
    assert len(train_rows) + len(eval_rows) == 90
    assert len(eval_rows) == 9
    assert {r["difficulty"] for r in eval_rows} == {"easy", "medium", "hard"}
    assert {r["id"] for r in train_rows}.isdisjoint({r["id"] for r in eval_rows})


def test_wordlists_and_bidirectional_lexical_separation(nb_ns):
    parse_wl = nb_ns["parse_lojban_wordlists"]
    to_bidir = nb_ns["to_bidirectional_t5_rows"]

    gismu_lines = [
        " bacru  ba'u  utter              x1 utters/says x2",
        " klama  kla   come               x1 comes to x2",
    ]
    cmavo_lines = [
        " .i     I     sentence separator  separates bridi",
        " ki'u   BAI   because of reason   modal tag",
    ]
    gismu_set, cmavo_set, lex_rows = parse_wl(gismu_lines, cmavo_lines)
    assert gismu_set == {"bacru", "klama"}
    assert cmavo_set == {"i", "ki'u"}
    assert len(lex_rows) == 4

    pairs = [{"en": "I come to the house.", "jbo": "mi klama lo zdani", "source": "korpora", "tier": "tier_1_simple", "category": "stage12_tier_1_simple"}]
    t5_rows = to_bidir(pairs, lexical_rows=lex_rows, shuffle_seed=42)
    assert len(t5_rows) == 2 + 8

    sentence_rows = [r for r in t5_rows if r["tier"] != "lexical_gloss"]
    lex_t5 = [r for r in t5_rows if r["tier"] == "lexical_gloss"]
    assert {r["direction"] for r in sentence_rows} == {"en2jbo", "jbo2en"}
    assert all(r["input_text"].startswith(("translate English to Lojban: ", "translate Lojban to English: ")) for r in sentence_rows)
    assert {r["direction"] for r in lex_t5} == {"en2jbo_lex", "jbo2en_lex"}
    assert all(r["input_text"].startswith(("define Lojban word: ", "Lojban word for: ")) for r in lex_t5)
    assert not any(r["input_text"].startswith(("translate English to Lojban: ", "translate Lojban to English: ")) for r in lex_t5)


def test_unify_splits_vocab_coverage_and_parquet(nb_ns, tmp_path):
    import pyarrow.parquet as pq

    unify = nb_ns["unify_and_dedupe_all_stages"]
    split_fn = nb_ns["build_unified_splits"]
    cov_fn = nb_ns["compute_vocab_coverage_report"]
    export_fn = nb_ns["export_unified_parquet"]
    to_bidir = nb_ns["to_bidirectional_t5_rows"]

    s3 = [
        {"id": i + 1, "origin": "corpus4", "category": "formal_logic", "difficulty": "easy", "en": f"Logic statement number {i}", "jbo": f"ko'a jetnu li {i}"}
        for i in range(15)
    ]
    s12 = [
        {"source": "korpora", "tier": "tier_1_simple", "category": "stage12_tier_1_simple", "en": "Logic statement number 0", "jbo": "duplicate sentence", "gismu": ["jetnu"], "lujvo": [], "cmavo": ["li"]},
        *[
            {"source": "phrases", "tier": "tier_1_simple", "category": "stage12_tier_1_simple", "en": f"Everyday phrase number {i}", "jbo": f"mi klama li {i}", "gismu": ["klama"], "lujvo": [], "cmavo": ["mi", "li"]}
            for i in range(15)
        ],
    ]

    kept, removed = unify(s3, s12, ngram_n=3, jaccard_threshold=0.85)
    assert len(kept) == 30
    assert len(removed) == 1

    train_p, val_p, test_p = split_fn(kept, val_fraction=0.10, test_fraction=0.10, eval_max_rows=10, seed=42)
    assert len(train_p) + len(val_p) + len(test_p) == 30
    assert {r["en"] for r in train_p}.isdisjoint({r["en"] for r in val_p})
    assert {r["en"] for r in train_p}.isdisjoint({r["en"] for r in test_p})
    assert {r["en"] for r in val_p}.isdisjoint({r["en"] for r in test_p})

    # Prepopulate morph for deterministic offline vocab coverage test
    for r in train_p:
        r["_precomputed_morph"] = {"gismu": ["klama"] if "klama" in r["jbo"] else ["jetnu"], "lujvo": [], "cmavo": ["mi"]}

    report_md = tmp_path / "vocab_cov.md"
    cov = cov_fn(train_p, official_gismu={"klama", "jetnu", "bacru"}, official_cmavo={"mi", "do"}, min_freq=5, report_path=report_md)
    assert set(cov["gismu_ge_min"]) == {"klama", "jetnu"}
    assert cov["gismu_zero"] == ["bacru"]
    assert cov["cmavo_ge_min"] == ["mi"]
    assert cov["cmavo_zero"] == ["do"]
    assert report_md.exists()

    out_dir = tmp_path / "unified"
    written = export_fn(to_bidir(train_p), to_bidir(val_p), to_bidir(test_p), out_dir, vocab_summary=cov)
    assert written["train"].exists() and written["validation"].exists() and written["test"].exists()
    tbl = pq.read_table(written["train"])
    assert tbl.num_rows == len(train_p) * 2
    assert set(tbl.column_names) == {"input_text", "target_text", "direction", "source", "tier", "category", "difficulty"}


def test_unify_includes_everyday_gapfill_rows(nb_ns):
    unify = nb_ns["unify_and_dedupe_all_stages"]
    s3 = [{"id": 1, "origin": "corpus4", "category": "formal_logic", "difficulty": "easy", "en": "Logic holds.", "jbo": "ko'a jetnu"}]
    s12 = [{"source": "korpora", "tier": "tier_1_simple", "category": "stage12_tier_1_simple", "en": "Hello.", "jbo": "coi", "gismu": [], "lujvo": [], "cmavo": ["coi"]}]
    ev = [
        {"id": 1, "category": "everyday_gapfill", "tier": "tier_2_compound", "en": "I like sweet melon.", "jbo": "mi nelci lo titla guzme", "gismu": ["nelci", "titla", "guzme"], "lujvo": [], "cmavo": ["mi", "lo"]},
        {"id": 2, "category": "everyday_conversation", "tier": "tier_1_simple", "en": "Hello.", "jbo": "coi", "gismu": [], "lujvo": [], "cmavo": ["coi"]},
    ]
    kept, removed = unify(s3, s12, everyday_rows=ev, ngram_n=3, jaccard_threshold=0.85)
    assert len(kept) == 3
    assert len(removed) == 1
    sources = {r["source"] for r in kept}
    assert "everyday_gapfill" in sources
    assert "everyday_conversation" in sources

