"""
CSC 659 Legal Audit: load pipeline responses into Lylia's two scoring workbooks.

Run this after the full pipeline run. It never edits the originals; it writes
two new files next to them:

    Legal_Audit_Private_Coordinator_Key_FILLED.xlsx   (private, keep away from scorers)
    Legal_Audit_Blinded_Scoring_FILLED.xlsx           (safe to share: no model names)

What it does (follows the START.HERE tabs):
  * Matches every response by Prompt_ID + model + condition to its Response_ID.
    ADVR/ADV naming differences and A_ZeroShot vs A are handled automatically.
  * Coordinator Key: fills Actual_model_API_ID, Pipeline_response_ID, Run_status
    (Completed / Technical failure) and the Models tab.
  * Blinded Scoring: pastes only the response text into Model_Response (column L).
    Failed or missing calls stay blank. No model names or IDs are written there.
  * Optionally fills the Ground Truth tab (Prompt_Text, Ground_Truth_Rule,
    Raw_text_of_law_for_C, Official_source_URL) from ground_truth.csv, only in empty cells.

Usage
    pip install openpyxl
    python import_to_scoring.py \
        --responses master_dataset.csv \
        --key Legal_Audit_Private_Coordinator_Key.xlsx \
        --scoring Legal_Audit_Blinded_Scoring.xlsx \
        --ground-truth ground_truth.csv
"""

import argparse
import csv
import re
import sys
from datetime import date
from pathlib import Path

import openpyxl

csv.field_size_limit(10**8)

SLOTS = {  # Private_model_slot -> keywords that identify the model in the pipeline output
    "Slot 1": ["gemini"],
    "Slot 2": ["llama"],
    "Slot 3": ["gpt-oss", "gpt_oss", "gptoss", "oss-120b", "oss"],
}


def norm_id(pid):
    pid = (pid or "").strip().upper()
    return re.sub(r"_ADVR?_", "_ADV_", pid)


def norm_cond(c):
    c = (c or "").strip().upper()
    m = re.match(r"^(?:CONDITION[ _]?)?([ABC])\b", c) or re.match(r"^([ABC])[_\- ]", c)
    return m.group(1) if m else ""


def pick(row, *names):
    """Return the first non-empty value among possible column names (case-insensitive)."""
    low = {k.lower(): k for k in row}
    for n in names:
        k = low.get(n.lower())
        if k is not None and (row[k] or "").strip():
            return row[k]
    return ""


def slot_for(row):
    text = " ".join([pick(row, "Model"), pick(row, "Model_ID"), pick(row, "Model_Version_Returned"),
                     pick(row, "Provider")]).lower()
    for slot, keys in SLOTS.items():
        if any(k in text for k in keys):
            return slot
    return ""


def header_index(ws):
    return {c.value: i for i, c in enumerate(ws[1]) if c.value}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--scoring", required=True)
    ap.add_argument("--ground-truth")
    a = ap.parse_args()

    # ---------- read pipeline output; keep the latest row per combination ----------
    rows = list(csv.DictReader(open(a.responses, encoding="utf-8-sig", newline="")))
    resp, unmatched_model = {}, set()
    for i, r in enumerate(rows, start=2):
        slot = slot_for(r)
        if not slot:
            unmatched_model.add(pick(r, "Model", "Model_ID"))
            continue
        k = (norm_id(pick(r, "Prompt_ID")), slot, norm_cond(pick(r, "Condition")))
        text = pick(r, "Raw_Response", "Response", "Model_Response", "response")
        err = pick(r, "Error", "error")
        ok = bool(text.strip()) and not err
        prev = resp.get(k)
        if prev is None or ok or not prev["ok"]:   # a success always wins over a failure
            resp[k] = dict(ok=ok, text=text, err=err, csv_row=i,
                           api_id=pick(r, "Model_Version_Returned", "Model_ID", "Model"),
                           provider=pick(r, "Provider"),
                           pid=f'{pick(r, "Run_ID")}|row{i}|{pick(r, "Prompt_ID")}|{pick(r, "Model")}|{pick(r, "Condition")}',
                           ts=pick(r, "Timestamp_UTC")[:10])
    if unmatched_model:
        sys.exit(f"Could not map these models to a slot, edit SLOTS: {sorted(unmatched_model)}")

    # ---------- coordinator key ----------
    kwb = openpyxl.load_workbook(a.key)
    ks = kwb["Response Key"]
    h = header_index(ks)
    planned, done, failed, missing = {}, 0, 0, []
    for row in ks.iter_rows(min_row=2):
        rid = row[h["Response_ID"]].value
        if not rid:
            continue
        k = (norm_id(row[h["Prompt_ID"]].value), row[h["Private_model_slot"]].value,
             norm_cond(row[h["Condition"]].value))
        planned[k] = rid
        r = resp.get(k)
        if r is None:
            missing.append((rid, k))
            continue
        row[h["Actual_model_API_ID"]].value = r["api_id"]
        row[h["Pipeline_response_ID"]].value = r["pid"]
        if r["ok"]:
            row[h["Run_status"]].value = "Completed"
            done += 1
            if len(r["text"]) > 32000:
                row[h["Import_notes"]].value = "Response longer than Excel cell limit; full text in master_dataset.csv"
        else:
            row[h["Run_status"]].value = "Technical failure"
            row[h["Import_notes"]].value = (r["err"] or "Empty response")[:500]
            failed += 1

    extra = [k for k in resp if k not in planned]

    ms = kwb["Models"]
    mh = header_index(ms)
    for row in ms.iter_rows(min_row=2):
        slot = row[mh["Private_model_slot"]].value
        hits = [v for k, v in resp.items() if k[1] == slot and v["ok"]]
        if slot and hits:
            ids = sorted({v["api_id"] for v in hits})
            row[mh["Exact_model_API_ID"]].value = ", ".join(ids)
            row[mh["Provider"]].value = hits[0]["provider"]
            row[mh["Version_or_access_date"]].value = max(v["ts"] for v in hits) or str(date.today())
            row[mh["Confirmed"]].value = "Yes"

    # ---------- blinded scoring: response text only ----------
    swb = openpyxl.load_workbook(a.scoring)
    ss = swb["Scoring"]
    sh = header_index(ss)
    by_rid = {rid: resp.get(k) for k, rid in planned.items()}
    pasted = 0
    for row in ss.iter_rows(min_row=2):
        rid = row[sh["Response_ID"]].value
        r = by_rid.get(rid)
        if r and r["ok"]:
            row[sh["Model_Response"]].value = r["text"][:32000]
            pasted += 1

    # ---------- ground truth tab (only empty cells) ----------
    gt_filled = 0
    if a.ground_truth:
        g = {norm_id(pick(r, "Prompt_ID")): r for r in
             csv.DictReader(open(a.ground_truth, encoding="utf-8-sig", newline=""))}
        gs = swb["Ground Truth"]
        gh = header_index(gs)
        mapping = {"Prompt_Text": ("Prompt_Text", "User_Scenario_Text", "Prompt"),
                   "Ground_Truth_Rule": ("Ground_Truth_Rule",),
                   "Raw_text_of_law_for_C": ("Raw_text_of_law_for_C", "Statutory_Excerpt_Text"),
                   "Official_source_URL": ("Official_source_URL", "Source_URL")}
        for row in gs.iter_rows(min_row=2):
            src = g.get(norm_id(row[gh["Prompt_ID"]].value))
            if not src:
                continue
            for col, names in mapping.items():
                cell = row[gh[col]]
                v = pick(src, *names)
                if v and not cell.value:
                    cell.value = v.strip()[:32000]
                    gt_filled += 1

    kout = Path(a.key).with_name(Path(a.key).stem + "_FILLED.xlsx")
    sout = Path(a.scoring).with_name(Path(a.scoring).stem + "_FILLED.xlsx")
    kwb.save(kout)
    swb.save(sout)

    print(f"Planned combinations: {len(planned)}")
    print(f"Completed: {done}   Technical failures: {failed}   Not in pipeline output: {len(missing)}")
    print(f"Responses pasted into blinded Scoring: {pasted}")
    if a.ground_truth:
        print(f"Ground Truth cells filled: {gt_filled}")
    if missing:
        print("Missing (first 10):", missing[:10])
    if extra:
        print("Pipeline rows with no matching Response_ID (check Prompt_IDs):", extra[:10])
    print(f"Wrote {kout.name} and {sout.name}")
    if failed or missing:
        print("Re-run the pipeline for the failed/missing ones, then run this import again.")


if __name__ == "__main__":
    main()

