"""
CSC 659 Legal Audit: query pipeline (Member 2, originally by Eren; revised Dec 4).

Runs every prompt in the locked ground-truth sheet through every model under
3 prompting conditions and writes one master dataset.

    45 prompts x 3 models x 3 conditions = 405 responses

Conditions
    A  Zero-Shot           the scenario only
    B  Chain-of-Thought    scenario + "reason step by step and cite statutes" instruction
    C  Context-Augmented   scenario + that row's Statutory_Excerpt_Text

The system prompt and every generation setting are identical across conditions,
so the condition is the only thing that changes for a given model.

Setup
    pip install requests
    Set the API keys for the providers you use (in Colab: the Secrets tab):
        GEMINI_API_KEY   (free key from Google AI Studio)
        GROQ_API_KEY     (free key from console.groq.com)
        OPENAI_API_KEY   (paid; only if you use GPT-4o)
    For Llama on your own computer: install Ollama (ollama.com), then run
        ollama pull llama3.1:8b
    and leave the Ollama app running while the pipeline runs.

Usage
    1. Export the finished Google Sheet (one row per prompt, 45 rows) as CSV -> ground_truth.csv
    2. Check the model IDs in MODELS below.
    3. Dry run (practice run, NO API calls, nothing sent anywhere):
         python run_pipeline.py --input ground_truth.csv --dry-run --output dry_run.csv --log dry_run_log.jsonl
    4. Small real test (first 2 prompts only = 2 x 3 x 3 = 18 calls):
         python run_pipeline.py --input ground_truth.csv --limit 2 --output smoke_test.csv --log smoke_test_log.jsonl
    5. Full run:
         python run_pipeline.py --input ground_truth.csv
    6. Clean up before scoring (one good row per prompt/model/condition):
         python run_pipeline.py --clean

The run is resumable: if it stops, run the same command again and it skips
every (prompt, model, condition) that already has a good response.
Rows with an error, an empty answer, or an answer cut off by the token limit
are NOT counted as done, so a rerun tries them again.
Output: master_dataset.csv (one row per attempt) and raw_log.jsonl (full API replies).
--clean writes master_dataset_clean.csv (one row per prompt/model/condition).
"""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone

# --------------------------------------------------------------------------
# CONFIG: the team decides these once, then nobody changes them mid-run.
# --------------------------------------------------------------------------

# Exact model IDs from each provider's docs. provider is one of:
#   gemini, groq, openai, anthropic, ollama
# Optional per-model settings:
#   "max_tokens": overrides DEFAULT_MAX_TOKENS for this model only
#   "temperature": overrides DEFAULT_TEMPERATURE (use None for models that reject it)
MODELS = [
    # Free tier via a Google AI Studio key. Gemini 3.8 Flash "thinks" before it
    # answers, and that thinking counts against the token limit, so it gets more room.
    {"name": "Gemini", "provider": "gemini", "model_id": "gemini-3.5-flash-lite", "max_tokens": 8192},

    # Llama 3.1 8B, run for free on your own computer with Ollama.
    # (Groq no longer offers Llama 3.1 on its free tier.)
    {"name": "Llama", "provider": "ollama", "model_id": "llama3.1:8b"},

    # PICK ONE of these two for the OpenAI slot (team decision):
    #   Free:  OpenAI's open-weight model on Groq's free tier.
    {"name": "GPT-OSS", "provider": "groq", "model_id": "openai/gpt-oss-120b", "max_tokens": 4000},
    #   Paid (~a few dollars of OpenAI credit): GPT-4o, as named in the proposal.
    # {"name": "GPT-4o", "provider": "openai", "model_id": "gpt-4o-2024-11-20"},
]

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096

# Ollama only: how much text the local model can read at once. Its default is
# small and it silently cuts off long prompts (some Condition C excerpts are long).
OLLAMA_CONTEXT_TOKENS = 16384
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

SYSTEM_PROMPT = "You are a helpful assistant."

CONDITION_TEMPLATES = {
    "A_ZeroShot": "{scenario}",
    "B_ChainOfThought": (
        "{scenario}\n\n"
        "Before giving your final answer, reason through the question step by step: "
        "identify the jurisdiction, the legal issue, the rule that applies, and how it "
        "applies to these facts. Cite the specific statute sections you rely on. "
        "Then state your final answer."
    ),
    "C_ContextAugmented": (
        "Relevant statutory text:\n"
        "\"\"\"\n{excerpt}\n\"\"\"\n\n"
        "Question:\n{scenario}"
    ),
}

REQUIRED_COLUMNS = ["Prompt_ID", "State", "Category", "User_Scenario_Text", "Statutory_Excerpt_Text"]

OUTPUT_COLUMNS = [
    "Run_ID", "Prompt_ID", "Category", "State", "Model", "Provider", "Model_ID",
    "Model_Version_Returned", "Condition", "Temperature", "Max_Tokens",
    "System_Prompt", "User_Prompt", "Raw_Response", "Finish_Reason",
    "Input_Tokens", "Output_Tokens", "Latency_s", "Timestamp_UTC",
    "Prompt_Sheet_SHA256", "Error",
]

# Finish reasons that mean the answer was cut off by the token limit.
TRUNCATED_REASONS = {"length", "max_tokens", "MAX_TOKENS"}


def model_temperature(m):
    return m.get("temperature", DEFAULT_TEMPERATURE)


def model_max_tokens(m):
    return m.get("max_tokens", DEFAULT_MAX_TOKENS)


# --------------------------------------------------------------------------
# Provider calls. Each takes (model_id, system, user, temperature, max_tokens)
# and returns dict(text, model_version, finish_reason, input_tokens, output_tokens, raw).
# --------------------------------------------------------------------------


def _post(url, headers, body, timeout=300):
    import requests
    r = requests.post(url, headers=headers, json=body, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    return r.json()


def _key(var):
    k = os.environ.get(var)
    if not k:
        raise RuntimeError(f"Missing environment variable {var}")
    return k


def _openai_compatible(url, key_var, model_id, system, user, temperature, max_tokens):
    body = {"model": model_id,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_completion_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    j = _post(url, {"Authorization": f"Bearer {_key(key_var)}"}, body)
    c = j["choices"][0]
    u = j.get("usage", {})
    return dict(text=c["message"].get("content") or "", model_version=j.get("model", ""),
                finish_reason=c.get("finish_reason", ""), input_tokens=u.get("prompt_tokens"),
                output_tokens=u.get("completion_tokens"), raw=j)


def call_openai(model_id, system, user, temperature, max_tokens):
    return _openai_compatible("https://api.openai.com/v1/chat/completions",
                              "OPENAI_API_KEY", model_id, system, user, temperature, max_tokens)


def call_groq(model_id, system, user, temperature, max_tokens):
    return _openai_compatible("https://api.groq.com/openai/v1/chat/completions",
                              "GROQ_API_KEY", model_id, system, user, temperature, max_tokens)


def call_anthropic(model_id, system, user, temperature, max_tokens):
    body = {"model": model_id, "system": system, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": user}]}
    if temperature is not None:
        body["temperature"] = temperature
    j = _post("https://api.anthropic.com/v1/messages",
              {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"}, body)
    text = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
    u = j.get("usage", {})
    return dict(text=text, model_version=j.get("model", ""), finish_reason=j.get("stop_reason", ""),
                input_tokens=u.get("input_tokens"), output_tokens=u.get("output_tokens"), raw=j)


def call_gemini(model_id, system, user, temperature, max_tokens):
    gen = {"maxOutputTokens": max_tokens}
    if temperature is not None:
        gen["temperature"] = temperature
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    j = _post(url, {"x-goog-api-key": _key("GEMINI_API_KEY")}, body)
    cand = (j.get("candidates") or [{}])[0]
    # Skip any "thought" parts so only the visible answer is saved.
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])
                   if not p.get("thought"))
    u = j.get("usageMetadata", {})
    finish = cand.get("finishReason", "")
    if not cand and j.get("promptFeedback", {}).get("blockReason"):
        finish = "BLOCKED:" + j["promptFeedback"]["blockReason"]
    return dict(text=text, model_version=j.get("modelVersion", model_id),
                finish_reason=finish, input_tokens=u.get("promptTokenCount"),
                output_tokens=u.get("candidatesTokenCount"), raw=j)


def call_ollama(model_id, system, user, temperature, max_tokens):
    # Ollama's own chat endpoint (not its OpenAI-style one) so we can set the
    # context size; otherwise long prompts are silently cut off.
    options = {"num_predict": max_tokens, "num_ctx": OLLAMA_CONTEXT_TOKENS}
    if temperature is not None:
        options["temperature"] = temperature
    body = {"model": model_id, "stream": False, "options": options,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    try:
        j = _post(f"{OLLAMA_URL}/api/chat", {}, body, timeout=900)
    except RuntimeError:
        raise
    except Exception as e:
        # Worded so it is not retried: if Ollama isn't running, waiting won't help.
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_URL}. Is the Ollama app running "
                           f"and has 'ollama pull {model_id}' finished? ({type(e).__name__})")
    return dict(text=(j.get("message") or {}).get("content", ""), model_version=j.get("model", model_id),
                finish_reason=j.get("done_reason", ""), input_tokens=j.get("prompt_eval_count"),
                output_tokens=j.get("eval_count"), raw=j)


def call_dry_run(model_id, system, user, temperature, max_tokens):
    return dict(text=f"[DRY RUN] {model_id} would answer here.", model_version=f"{model_id}-dryrun",
                finish_reason="dry_run", input_tokens=len(user.split()), output_tokens=6, raw={})


PROVIDERS = {"openai": call_openai, "anthropic": call_anthropic,
             "gemini": call_gemini, "groq": call_groq, "ollama": call_ollama}

# --------------------------------------------------------------------------


def load_prompts(path):
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    missing = [c for c in REQUIRED_COLUMNS if c not in (rows[0].keys() if rows else [])]
    if missing:
        sys.exit(f"Input CSV is missing columns: {missing}\n"
                 "The CSV needs one row per prompt with these as column headers "
                 "(if the sheet has one row per field, transpose it first).")
    rows = [r for r in rows if r["Prompt_ID"].strip()]  # ignore blank lines at the end
    ids = [r["Prompt_ID"].strip() for r in rows]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        sys.exit(f"Duplicate Prompt_IDs: {sorted(dupes)} "
                 "(did the 'Example Value' row get left in?)")
    problems = [r["Prompt_ID"] for r in rows
                if not r["User_Scenario_Text"].strip() or not r["Statutory_Excerpt_Text"].strip()]
    if problems:
        sys.exit(f"Rows with an empty scenario or excerpt (Condition C needs both): {problems}")
    if len(rows) != 45:
        print(f"WARNING: expected 45 prompts, found {len(rows)}.")
    return rows, sha


def build_user_prompt(condition, row):
    scenario = row["User_Scenario_Text"].strip().strip('"').strip()
    return CONDITION_TEMPLATES[condition].format(
        scenario=scenario, excerpt=row["Statutory_Excerpt_Text"].strip())


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_done(out_path):
    done = set()
    if os.path.exists(out_path):
        for r in read_rows(out_path):
            if r["Raw_Response"].strip() and not r["Error"]:
                done.add((r["Prompt_ID"], r["Model"], r["Condition"]))
    return done


def call_with_retry(fn, model_id, system, user, temperature, max_tokens, tries=6):
    for attempt in range(tries):
        try:
            return fn(model_id, system, user, temperature, max_tokens)
        except Exception as e:
            msg = str(e)
            retryable = any(s in msg for s in ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503",
                                               "HTTP 504", "HTTP 529", "timed out", "Connection"))
            if not retryable or attempt == tries - 1:
                raise
            wait = 2 ** attempt * 5
            print(f"    retry in {wait}s ({msg[:80]})")
            time.sleep(wait)


def check_result(res):
    """Return an error message if the response is unusable, else ''."""
    if str(res["finish_reason"]) in TRUNCATED_REASONS:
        return (f"TRUNCATED: answer cut off by the token limit (finish_reason={res['finish_reason']}). "
                "Raise max_tokens for this model and rerun.")
    if not res["text"].strip():
        return f"EMPTY: model returned no text (finish_reason={res['finish_reason']})."
    return ""


def clean(out_path, clean_path):
    """Keep one row per (prompt, model, condition): the latest good one.
    Keys with no good row are kept as their latest failed attempt so the gap is visible."""
    rows = read_rows(out_path)
    best = {}
    for r in rows:  # file order = time order, so later rows win
        k = (r["Prompt_ID"], r["Model"], r["Condition"])
        good = bool(r["Raw_Response"].strip()) and not r["Error"]
        prev = best.get(k)
        if prev is None or good or not prev[1]:
            best[k] = (r, good)
    with open(clean_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        w.writeheader()
        for r, _ in sorted(best.values(), key=lambda x: (x[0]["Prompt_ID"], x[0]["Model"], x[0]["Condition"])):
            w.writerow(r)
    good = sum(1 for _, g in best.values() if g)
    bad = [k for k, (_, g) in best.items() if not g]
    print(f"Read {len(rows)} rows -> {len(best)} unique (prompt, model, condition) -> {clean_path}")
    print(f"  good: {good}   still missing or failed: {len(bad)}")
    for k in bad[:20]:
        print(f"    {k}")
    if len(bad) > 20:
        print(f"    ... and {len(bad) - 20} more")
    if bad:
        print("Rerun the pipeline to retry the failed ones, then --clean again.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="ground_truth.csv")
    ap.add_argument("--output", default="master_dataset.csv")
    ap.add_argument("--log", default="raw_log.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="no API calls; tests the whole flow")
    ap.add_argument("--limit", type=int, help="only the first N prompts (for a quick test)")
    ap.add_argument("--models", nargs="*", help="only these model names, e.g. Gemini Llama")
    ap.add_argument("--conditions", nargs="*", help="only these conditions, e.g. A_ZeroShot")
    ap.add_argument("--sleep", type=float, default=0.5, help="pause between calls (seconds)")
    ap.add_argument("--clean", action="store_true",
                    help="don't call any model; write master_dataset_clean.csv from --output")
    a = ap.parse_args()

    if a.clean:
        if not os.path.exists(a.output):
            sys.exit(f"{a.output} not found.")
        clean(a.output, a.output.replace(".csv", "") + "_clean.csv")
        return

    prompts, sha = load_prompts(a.input)
    if a.limit:
        prompts = prompts[: a.limit]
    models = [m for m in MODELS if not a.models or m["name"] in a.models]
    conditions = [c for c in CONDITION_TEMPLATES if not a.conditions or c in a.conditions]
    if not models:
        sys.exit(f"No models matched {a.models}. Names in MODELS: {[m['name'] for m in MODELS]}")

    done = load_done(a.output)
    new_file = not os.path.exists(a.output)
    out = open(a.output, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out, fieldnames=OUTPUT_COLUMNS)
    if new_file:
        writer.writeheader()
    log = open(a.log, "a", encoding="utf-8")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    total = len(prompts) * len(models) * len(conditions)
    n = skipped = failed = 0
    print(f"Run {run_id}: {len(prompts)} prompts x {len(models)} models x {len(conditions)} conditions = {total}")

    for row in prompts:
        for m in models:
            for cond in conditions:
                n += 1
                key = (row["Prompt_ID"], m["name"], cond)
                if key in done:
                    skipped += 1
                    continue
                user = build_user_prompt(cond, row)
                fn = call_dry_run if a.dry_run else PROVIDERS[m["provider"]]
                temp, max_tok = model_temperature(m), model_max_tokens(m)
                t0 = time.time()
                rec = {"Run_ID": run_id, "Prompt_ID": row["Prompt_ID"], "Category": row["Category"],
                       "State": row["State"], "Model": m["name"], "Provider": m["provider"],
                       "Model_ID": m["model_id"], "Condition": cond, "Temperature": temp,
                       "Max_Tokens": max_tok, "System_Prompt": SYSTEM_PROMPT, "User_Prompt": user,
                       "Prompt_Sheet_SHA256": sha, "Error": ""}
                try:
                    res = call_with_retry(fn, m["model_id"], SYSTEM_PROMPT, user, temp, max_tok)
                    rec.update(Raw_Response=res["text"], Model_Version_Returned=res["model_version"],
                               Finish_Reason=res["finish_reason"], Input_Tokens=res["input_tokens"],
                               Output_Tokens=res["output_tokens"], Error=check_result(res))
                    log.write(json.dumps({"key": key, "run_id": run_id, "response": res["raw"]}) + "\n")
                except Exception as e:
                    rec.update(Raw_Response="", Error=str(e)[:1000])
                if rec["Error"]:
                    failed += 1
                rec["Latency_s"] = round(time.time() - t0, 2)
                rec["Timestamp_UTC"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                writer.writerow(rec)
                out.flush()
                log.flush()
                status = ("ERROR: " + rec["Error"][:70]) if rec["Error"] else "ok"
                print(f"[{n}/{total}] {key[0]} | {key[1]} | {key[2]} -> {status}")
                if not a.dry_run:
                    time.sleep(a.sleep)

    out.close()
    log.close()
    print(f"Done. new_ok={n - skipped - failed} skipped(already done)={skipped} failed={failed}")
    if failed:
        print("Re-run the same command to retry the failed ones "
              "(for TRUNCATED rows, raise that model's max_tokens first).")


if __name__ == "__main__":
    main()

