# How Reliable Is LLM-as-a-Judge for RAG Evaluation?
**Agreement with reference and human labels, and sources of bias (position and verbosity)**

**Arrola Ashok** · **Prof. Ramakrishna Kolikipogu**
Department of Information Technology, Chaitanya Bharathi Institute of Technology (CBIT), Hyderabad, India
ashok.arrola@gmail.com · ramakrishna_it@cbit.ac.in

Generative AI Course-End Project · M.Tech (AI & Robotics), III Semester

![App: Ask & judge](docs/screenshots/07_ask_and_judge.png)

---

## Overview
Many teams evaluate RAG (Retrieval-Augmented Generation) systems by asking another LLM to grade the answers ("LLM-as-a-Judge"). This project measures **whether those grades can be trusted**:

1. **Agreement:** how closely LLM judges agree with reference labels and with human labels.
2. **Bias:** whether judges change their verdict when only the **order** of answers changes (position bias), or give higher scores to answers padded with empty text (verbosity bias).
3. **Fixes:** whether a rubric prompt, swap-aggregation and multi-judge voting reduce these biases.

Everything runs from a **Gradio web app** on a free Google Colab T4 GPU.

## Pipeline
```
SQuAD + WikiEval ─► MiniLM embeddings ─► ChromaDB ─► Llama 3.2 3B (RAG answers)
                                                         │
                       automatic reference labels ◄──────┤──► 50 human labels (manual check)
                                                         ▼
                         LLM judges: Qwen2.5 7B, Gemma2 9B (naive + rubric prompts)
                                                         ▼
     Agreement: Cohen's κ, Spearman ρ, bootstrap 95% CI, WikiEval pairwise accuracy
                                                         ▼
     Bias tests: position (swap A/B), verbosity (padding) ─► Bias found? ─► fixes ─► re-test
                                                         ▼
                              Results: tables, charts, summary.json, Gradio app
```

## Components
| Part | Choice |
|---|---|
| Documents | SQuAD v1.1 validation: all 2,067 unique paragraphs (1 paragraph = 1 chunk) |
| Test questions | 300 SQuAD questions (one per paragraph, random, seed 42) |
| Embeddings / vector DB | `all-MiniLM-L6-v2` / ChromaDB (cosine), top-4 retrieval |
| Generator | `llama3.2:3b` via Ollama |
| Judges | `qwen2.5:7b`, `gemma2:9b` via Ollama (optional: Gemini API) |
| Bias set | WikiEval: 50 questions × {grounded, ungrounded, poor} answers |
| App | Gradio (8 tabs) |

## Labels (how ground truth is obtained)
- **SQuAD:** reference labels are derived automatically from SQuAD gold answers (normalized containment or token-F1 ≥ 0.5). They are **validated against manual annotation** of a random 50-item subset by the author (Cohen's κ reported in `results/manual_check_result.json`).
- **WikiEval:** the dataset's construction-based quality tiers (grounded > ungrounded, grounded > poor) are used as pairwise reference labels.

## Metrics
| Metric | Meaning |
|---|---|
| Cohen's κ | Judge (score ≥ 4 = correct) vs reference labels, and vs human labels |
| Spearman ρ | Judge score (1–5) vs answer token-F1 |
| Bootstrap 95% CI | 1,000 resamples for κ and ρ |
| Pairwise accuracy | Judge scores good answer above ungrounded (faithfulness) and above poor (relevance) |
| Flip rate | Verdict changes when only the answer order is swapped (position bias) |
| Verbosity bias rate | Score increases after adding empty filler sentences |

## Key results (300 SQuAD questions, 2 judges)

| Result | Value |
|---|---|
| RAG retrieval hit@4 / answer accuracy / token-F1 | 0.86 / 0.77 / 0.74 |
| Automatic labels vs 50 human labels | Cohen's κ = 0.95 (98% raw agreement) |
| Judge vs reference labels (κ, 95% CI) | Qwen2.5-7B 0.24 [0.16, 0.32] · Gemma2-9B 0.46 [0.34, 0.58] · Ensemble 0.46 [0.34, 0.57] |
| Judge vs human labels (κ, n = 50) | Qwen 0.25 · Gemma 0.48 · **Ensemble 0.51** |
| WikiEval pairwise accuracy (good > ungrounded / good > poor) | 0.89–0.92 / 0.94–0.99 |
| Position bias: flip rate, naive → rubric | Gemma 0.05 → 0.02 · Qwen 0.09 → 0.06 |
| Verbosity bias rate, naive → rubric | Gemma 0.20 → 0.27 · Qwen 0.32 → 0.18 |

**Findings:** judges separate clearly good and bad answers well, but agree only fairly to moderately with reference labels on short RAG answers; combining two judges agrees best with humans. Position bias is small and the rubric prompt reduces it; verbosity bias is substantial and the rubric reduces it for one judge but increases it for the other, so prompt fixes are judge-dependent.

![Result charts](docs/screenshots/06_results_charts.png)

## Screenshots
| Tab | Screenshot |
|---|---|
| ① Data & index | [01_data_index.png](docs/screenshots/01_data_index.png) |
| ② RAG answers | [02_rag_answers.png](docs/screenshots/02_rag_answers.png) |
| ③ Manual labelling | [03_manual_labelling.png](docs/screenshots/03_manual_labelling.png) |
| ④ AI judging | [04_ai_judging.png](docs/screenshots/04_ai_judging.png) |
| ⑤ Bias tests | [05_bias_tests.png](docs/screenshots/05_bias_tests.png) |
| ⑥ Results | [06_results_tables.png](docs/screenshots/06_results_tables.png) · [06_results_charts.png](docs/screenshots/06_results_charts.png) |
| ⑦ Ask & judge | [07_ask_and_judge.png](docs/screenshots/07_ask_and_judge.png) · [07_judge_disagreement.png](docs/screenshots/07_judge_disagreement.png) |
| ⑧ Bias playground | [08_verbosity_bias.png](docs/screenshots/08_verbosity_bias.png) |

## Documentation and paper
| Document | File |
|---|---|
| **Complete project documentation** (problem, design, methodology, how to run, screenshots, results, challenges) | [docs/Project_Documentation.docx](docs/Project_Documentation.docx) |
| **IEEE research paper (Word)** | [paper/IEEE_Paper_LLM_Judge_RAG.docx](paper/IEEE_Paper_LLM_Judge_RAG.docx) |
| **IEEE research paper (LaTeX source)** | [paper/IEEE_Paper_LaTeX.zip](paper/IEEE_Paper_LaTeX.zip) |

## Repository structure
```
├── LLM_Judge_RAG_App_Colab.ipynb   # the complete application (setup + Gradio app)
├── requirements.txt
├── README.md
├── docs/
│   ├── Project_Documentation.docx   # complete end-to-end project documentation
│   └── screenshots/                 # app screenshots from the run
├── paper/
│   ├── IEEE_Paper_LLM_Judge_RAG.docx
│   └── IEEE_Paper_LaTeX.zip         # main.tex, refs.bib, IEEEtran.bst, figures
├── data/
│   ├── squad_questions.json        # 300 test questions + gold answers
│   ├── wikieval.json
│   └── manual_check.csv            # 50 human labels
└── results/
    ├── rag_answers.csv             # RAG answers + automatic labels
    ├── squad_judged.csv            # judge scores on RAG answers
    ├── wikieval_pointwise.csv      # judge scores, naive vs rubric prompt
    ├── position_test.csv, verbosity_test.csv
    ├── table_agreement_squad.csv, table_wikieval_pairwise.csv
    ├── table_position_bias.csv, table_verbosity_bias.csv
    ├── fig1_kappa.png, fig2_position_bias.png, fig3_verbosity_bias.png
    └── summary.json                # all key numbers
```

---

## How to run — start to end

### A. Before you start
1. Use Google Chrome, signed in to a Google account.
2. Open **https://colab.research.google.com** → **File → Upload notebook** → choose `LLM_Judge_RAG_App_Colab.ipynb`.
3. **Runtime → Change runtime type → T4 GPU → Save**.
4. Click **Connect** (top-right) and wait for the green tick.

### B. Run the 8 code cells one by one
Click **▶** on each cell, wait until it finishes, and check the expected output. Do **not** use *Run All*.

| Cell | Heading | Expected output | Time |
|---|---|---|---|
| 1 | 0.1 Check the GPU | Table with **Tesla T4** | 5 s |
| 2 | 0.2 Install Python libraries | Finishes (red *dependency resolver* text is normal) | 2 min |
| 3 | 0.3 Install Ollama | `Install complete` | 1 min |
| 4 | 0.3 Start Ollama | `Ollama is running` | 10 s |
| 5 | 0.4 Choose the models | `pulled llama3.2:3b`, `pulled qwen2.5:7b`, `pulled gemma2:9b` | 5–8 min |
| 6 | 0.5 Connect Google Drive | Allow Drive access → `Saving to: …/llm_judge_rag` | 1 min |
| 7 | Step 1 — Export files | `requirements.txt written` | 5 s |
| 8 | Step 2 — Launch the application | `Running on public URL: https://xxxx.gradio.live` | 30 s |

Cell 8 keeps running while the app is open. Keep the Colab tab open.

### C. Use the app (tabs left to right)
| Tab | Action | Output | Time |
|---|---|---|---|
| ① Data & index | **Load datasets and build index** | 2,067 paragraphs indexed, 300 questions, 50 WikiEval rows | ~2 min |
| ② RAG answers | **Generate RAG answers** | Retrieval hit@4, accuracy, F1, answer table | ~15 min |
| ③ Manual labelling | **Load answers to label** → mark all 50 Correct/Wrong → **Save labels** | κ between your labels and the automatic labels | 30–45 min |
| ④ AI judging | **Run AI judging** | Mean scores by answer type, scored table | ~60 min |
| ⑤ Bias tests | **Run bias tests** | Position and verbosity bias tables | ~35 min |
| ⑥ Results | **Compute metrics and charts** | 4 tables, 3 charts, `summary.json` | ~10 s |
| ⑦ Ask & judge | Type a question → **Answer and judge** | RAG answer, context, judge scores | ~20 s |
| ⑧ Bias playground | **Fill with a WikiEval example** → **Check position / verbosity bias** | Live bias verdict | ~10 s |

All outputs are saved to `MyDrive/llm_judge_rag/` on Google Drive. Every LLM output is cached there, so re-running any step after a disconnect is instant for finished work.

### D. Troubleshooting
| Problem | Fix |
|---|---|
| *Restart session* prompt after installs | Click it and continue with the next cell |
| `unexpected EOF (status code: 500)` | Ollama crashed (GPU memory). The code keeps one model in memory at a time and retries automatically. If it persists: stop cell 8, re-run cells 4 and 8, press the button again |
| Colab or the app disconnects | Re-run cells 1–8 and press the same button; cached work loads instantly |
| Low on time | Set `N_SQUAD` lower in cell 6, or untick one judge |

## Run locally (optional)
Install [Ollama](https://ollama.com), run `ollama pull llama3.2:3b qwen2.5:7b gemma2:9b`, `pip install -r requirements.txt`, then run the notebook in Jupyter (outputs go to `./llm_judge_rag/`). A GPU with ≥ 12 GB memory is recommended.

## Datasets
- SQuAD v1.1 — Rajpurkar et al., 2016 (`rajpurkar/squad` on Hugging Face)
- WikiEval — Es et al., RAGAS, 2023 (`explodinggradients/WikiEval` on Hugging Face)
