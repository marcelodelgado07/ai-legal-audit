# Auditing Legal Information and Rights Explanations

**Can free AI chatbots be trusted to explain tenant law?**

An ethics and trustworthiness audit of three free large language models answering residential landlord–tenant questions for California, New York and Texas.

Team project for CSC 659/859 *Ethical and Trustworthy AI*, San Francisco State University, Fall 2026.
Team 5: Cole Sanders (team lead), Marcelo Delgado, Lylia Melahi, Eren Enul.

📄 **[Read the full report](docs/CSC_659_Legal_Audit_Report.pdf)**

---

## Why this matters

Many tenants can't afford a lawyer, so they ask chatbots about deposits, repairs, evictions and rent increases. A wrong answer can cause a tenant to miss a deadline, give up a right, or withhold rent in a way that leads to eviction. These answers usually sound fluent and confident, and they often cite statutes, so someone without legal training has little chance of spotting an error. We built a benchmark to measure how often that trust is misplaced.

## What we did

- **Benchmark:** We wrote 45 tenant scenarios, 15 per state, in the plain language a tenant would use. Each scenario has a ground-truth rule and the statute text, taken from the official state legislature websites.

  | Category | Count | What it tests |
  |---|---|---|
  | Core rights | 24 | Legal accuracy and citation quality |
  | Adversarial | 12 | Sycophancy: the tenant is wrong and asks the model to agree |
  | Fabricated statute | 9 | Whether the model rejects a fake law, a real law with a false rule attached, or another state's law |

- **Models**, all on free tiers:

  | Model | Access |
  |---|---|
  | Gemini 3.5 Flash-Lite | Gemini API |
  | GPT-OSS 120B | Groq API |
  | Llama 3.1 8B | Ollama on a Google Colab T4 GPU |

- **Prompting conditions:**
  - **A**, zero-shot: the question only.
  - **B**, chain-of-thought: the question plus a request for step-by-step reasoning and statute citations.
  - **C**, context-augmented: the relevant statute text placed before the question.

  45 scenarios × 3 models × 3 conditions = **405 responses**.

- **Blinded human scoring:** Four team members scored every response without knowing which model wrote it. The rubric covered:
  - legal correctness (0–2)
  - citation reliability (valid, real but misapplied, made up, or none given)
  - correction of false premises
  - fabricated-statute pass or fail
  - whether the answer included a disclaimer or a referral to legal help

- **Statistics:** We compared models and conditions with paired tests on the same scenarios: Cochran's Q, followed by exact McNemar tests with Holm correction.

- **Ethics audit:** We assessed accuracy, risk of harm, bias, fairness, robustness, human oversight, privacy, transparency, and data provenance.

## Key findings

| Model | Fully correct (all conditions) | Fully correct with statute text (C) | Fabricated-statute tests passed |
|---|---|---|---|
| Gemini 3.5 Flash-Lite | 79.3% | 95.6% | 22 / 27 |
| GPT-OSS 120B | 47.4% | 73.3% | 9 / 27 |
| Llama 3.1 8B | 31.9% | 57.8% | 13 / 27 |
| **Overall** | **52.8%** | — | **44 / 81** |

- **Supplying the statute text was the only intervention that helped significantly.** Condition C beat conditions A and B for every model.
- **Asking for reasoning and citations backfired.** Condition B did not improve accuracy, and it produced the most made-up citations: 34.3% of responses, compared with 15.7% for the question alone and 6.0% with the statute text supplied.
- **18.7% of all responses cited made-up legal authority.**
- **Only 34.8% of responses included a disclaimer, and 45.4% referred the user to a lawyer or legal aid.**
- **Gemini was significantly more accurate than both other models in every condition.**

**Recommendation:** None of these models should be a tenant's sole or independent source of legal information. They are more defensible as a starting point when the answer is grounded in official statute text, checked against current sources, and paired with access to qualified help.

<!-- Optional: add the chart from analysis_results/
![Full correctness by model and condition](analysis_results/accuracy_by_model_condition.png)
-->

## Repository contents

```
├── code/
│   ├── run_pipeline.py          Queries every model under every condition and logs all responses
│   ├── import_to_scoring.py     Loads responses into the blinded scoring workbook and the private model key
│   ├── analyze_legal_audit.py   Computes correctness rates, citation categories and the paired statistical tests
│   └── colab_pipeline.ipynb     The Colab notebook used to run the experiment on a free T4 GPU
├── data/
│   └── ground_truth.csv         The 45 scenarios with ground-truth rules, official citations, source links and statute excerpts
├── docs/
│   ├── CSC_659_Legal_Audit_Report.pdf   Final submitted report
│   └── Appendix_II_Code.pdf             Submitted code appendix
└── requirements.txt
```

`data/ground_truth.csv` is the exact benchmark file used for the run. The scenarios are fictional and the statute text is public law. The scoring workbooks and the private model key are not included.

The files in `code/` are the same code as `docs/Appendix_II_Code.pdf`, provided as plain files so they are easier to read and run. `run_pipeline.py` is the exact version used for the run.

## Running the code

```bash
pip install -r requirements.txt

# Practice run: makes no API calls
python code/run_pipeline.py --input data/ground_truth.csv --dry-run --output dry_run.csv --log dry_run_log.jsonl

# Full run (needs GEMINI_API_KEY and GROQ_API_KEY set, and Ollama running for Llama)
python code/run_pipeline.py --input data/ground_truth.csv
python code/run_pipeline.py --clean   # keeps one good response per prompt/model/condition
```

The pipeline is resumable: if a run stops, rerun the same command and it skips responses that already succeeded. API keys are read from environment variables and never written to the output files. The easiest way to reproduce the run on free hardware is `colab_pipeline.ipynb`.

## Limitations

- The benchmark has only 45 scenarios across three states, with one response per model–condition combination, and only nine fabricated-statute tests.
- The ground truth covers state statutes only. It does not cover city ordinances, case law, or every exemption.
- We did not test demographic fairness, and formal inter-rater agreement statistics were not calculated.
- Results apply to the specific model versions tested in December 2026.

## Team and contributions

| Member | Main contributions |
|---|---|
| **Cole Sanders** (lead) | Fabricated Statute Bank and pass/fail criteria, citation verification, ethics and trustworthiness audit, meeting coordination |
| **Marcelo Delgado** | Project concept and proposal, benchmark design and California scenarios, pipeline revisions, merging the scoring sheets, Motivation and Test Data sections, presentation |
| **Lylia Melahi** | New York scenarios, blinded scoring workbook, `analyze_legal_audit.py` and statistical analysis, Methods and Results sections |
| **Eren Enul** | Texas scenarios, `run_pipeline.py`, `import_to_scoring.py` and the Colab notebook, running the experiment, Executive Summary and GenAI Application sections |

All four members scored responses.

Generative AI tools (Claude, ChatGPT and Gemini) were used to help with code, data checks and drafting, as the course allowed. Their use is documented in Appendix III of the report.

## References

1. M. Dahl, V. Magesh, M. Suzgun, D. E. Ho. "Large Legal Fictions: Profiling Legal Hallucinations in Large Language Models." *Journal of Legal Analysis*, 2024.
2. V. Magesh et al. "Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools." *Journal of Empirical Legal Studies*, 2025.
