# Detailed results

This file keeps every table, setting and check behind the story in the [README](../README.md). Section numbers match the notebooks.

> Route optimisation in mining and performance optimisation in software are described with similar words, but they are not the same kind of project. This study measures how often embedding-based search confuses such cases, tests several ways to fix it (including a HippoRAG-style knowledge graph), and traces where technology terms such as ".NET" get lost in a RAG + summary matching pipeline.

## Contents

1. [The problem](#1-the-problem)
2. [Related work](#2-related-work)
3. [Data](#3-data)
4. [Methods](#4-methods)
5. [Evaluation](#5-evaluation)
6. [Results](#6-results)
7. [Discussion](#7-discussion)
8. [Limitations](#8-limitations)
9. [Conclusion and next steps](#9-conclusion-and-next-steps)
10. [Reproducing the results](#10-reproducing-the-results)
11. [References](#11-references)
12. [Appendix: pilot study on video games](#appendix-pilot-study-on-video-games)

A shorter Turkish summary is in [RAPOR.md](../RAPOR.md).

## 1. The problem

Whether two texts are similar depends on the point of view. "Federated learning for traffic" and "federated learning for cyber-security" are close in method and far apart in application. Systems that look for similar projects, products or cases usually need both to match.

A single embedding vector does not separate these aspects. A dominant technical term can hide the difference in domain. Three of the baseline model's top-ranked wrong matches:

| Query | Model's first result | Shared | Different |
|---|---|---|---|
| Traffic: federated learning with particle swarms | Cyber-security: federated learning with swarm intelligence | Technique | Domain |
| Cyber-security: anomaly detection with Isolation Forest | Medicine: anomaly detection with Random Forest | Technique | Domain |
| Autonomous driving: semantic maps | Robotics: semantic maps | Function | Domain |

**Research questions**

- **Q1.** How often does embedding search rank same-function, different-domain texts near the top?
- **Q2.** Does using the domain explicitly reduce this error without losing true matches?
- **Q3.** Does representing the same information as a graph (HippoRAG-style) add anything?
- **Q4.** In long project documents, where in a chunk-retrieve-summarise pipeline is technology information lost?

**Contributions:** (1) a test design with explicit "trap" pairs that measures domain confusion directly; (2) a side-by-side comparison of LLM-free, LLM-assisted and graph-based methods under the same protocol; (3) a diagnosis of why the graph stays weak; (4) a step-by-step measurement of term loss in a RAG + summary pipeline.

## 2. Related work

**Aspect-based similarity.** Ostendorff et al. [1] represent papers with separate embeddings per aspect (task, method, dataset) and show that generic embeddings implicitly favour some aspects. CSFCube [2] is an expert-labelled collection for searching papers by a given facet. C-STS [3] defines sentence similarity under a stated condition. This study applies the same idea without training, using the domain extracted by an LLM.

**Narrow score range.** Contextual embeddings are known not to spread evenly in space [4]. The E5 model card also notes that scores cluster in 0.7-1 and that the ranking is what matters [5]. Rankings, not absolute scores, are evaluated here.

**Graph-based retrieval.** GraphRAG [6] builds an entity graph and summarises communities. HippoRAG [7] finds indirectly related texts with Personalized PageRank starting from the query's concepts; HippoRAG 2 [8] also adds passages to the graph. These methods were designed for question answering. Measuring text similarity with random walks is older: Ramage et al. [9] compare the walk distributions of two texts. The graph method here combines these two ideas.

## 3. Data

### 3.1 Research papers (Q1-Q3)

Source: the Papers with Code archive [10] (576,261 papers with title, abstract and task tags; CC BY-SA 4.0). Task tags were mapped by hand to a **domain** (e.g. "Intrusion Detection" → cyber-security) and a **function** (e.g. "Anomaly Detection" → anomaly detection).

Selection rules: exactly one domain and one function per paper; abstract of 150-400 words; at least 8 candidates per domain-function cell, at most 10 sampled; every function in at least 3 domains and every domain with at least 3 functions.

| Property | Value |
|---|---|
| Papers | 815 |
| Domains | 11 (medicine, autonomous driving, finance, cyber-security, energy, satellite imagery, pharma, marketing, robotics, traffic, news and social media) |
| Functions | 15 (anomaly detection, segmentation, object detection, time series, reinforcement learning, federated learning, explainability, clustering, active learning, domain adaptation, synthetic data, graph learning, optimisation, question answering, few-shot learning) |
| Filled domain-function cells | 83 |
| Average abstract length | 204 words |

Each paper serves as a query in turn; the other 814 are candidates:

| Pair type | Domain | Function | Per query (avg.) | Should rank |
|---|---|---|---|---|
| **True match** | same | same | 8.8 | top |
| **Partial match** | same | different | 83.6 | middle |
| **Trap** | different | same | 53.0 | bottom |
| Unrelated | different | different | rest | bottom |

### 3.2 Project documents (Q4)

192 synthetic Turkish project documents: 8 sectors × 8 functions × 4 back-end families (.NET, Java, Python, Node.js), with 2 families × 3 projects in each (sector, function) cell. Documents average 1,109 words (~2,400 tokens) and mention the technology only in the "Technical Architecture" section. In 64 documents the language and framework are never named; the technology can only be inferred from clues such as "Entity Framework migrations" or "Maven dependencies". The technology appears in the architecture section of all 128 explicit documents. Documents were generated with Gemini. The experiment was run twice on independently generated sets: in run 1 every LLM step of the pipeline under test used `gpt-oss-20b`; in run 2 every step used Gemini Flash-Lite (no free `gpt-oss-20b` endpoint was left), on Kaggle.

## 4. Methods

```mermaid
flowchart LR
    M[Text] --> E[E5 embedding] --> SM[Text score]
    M --> L[LLM extraction]
    L --> A[Domain and sector] --> SA[Domain score or gate]
    L --> F[Function] --> SF[Function score]
    L --> T[Triple graph] --> SG[Overlap or walk]
    SM --> B[Combined ranking]
    SA --> B
    SF --> B
    SG --> B
```

### 4.1 Text score

Texts (title + abstract) are embedded with `multilingual-e5-large-instruct` and compared with cosine similarity. Five variants were tested: BM25; E5 without instruction; a generic retrieval instruction on the query side only; "retrieve similar projects" on both sides (**baseline**); and an instruction saying "the same function in a different domain is not a match" on both sides.

### 4.2 Information extraction

`gpt-oss-20b` extracts five fields as JSON: specific domain, broad sector, function, techniques and entities. **The model is not given the test set's domain or function lists.** Example:

```json
{"domain": "traffic signal control", "industry": "transportation",
 "function": "queue length prediction",
 "technique": ["grey model", "fourier error correction"],
 "entities": ["intersection", "vehicle arrival rate"]}
```

### 4.3 Using the domain

Scores are first converted to z-scores within each query: $z_q(d) = (s(q,d) - \mu_q)/\sigma_q$.

- **Write into the text:** the extracted fields are prepended (`Domain: ... Function: ...`) and the text is re-embedded. Domain-only and function-only versions were also tested.
- **Domain score:** the embedding similarity of "sector: domain" is added with a weight $w$: $S(q,d) = z_q^{\text{text}}(d) + w \cdot z_q^{\text{domain}}(d)$. Texts without an extracted domain get 0.
- **Domain gate:** candidates whose domain score is below a threshold $\tau$ are moved to the end of the list.

### 4.4 Graph

Nodes are texts and extracted values. A value's weight depends on its rarity and type: $w_v = \lambda_{\text{type}(v)} \cdot \ln(1 + N/\text{df}(v))$, with $\lambda = 1$ for domain, sector and function and $0.5$ for technique and entity. Values of the same type that are mutual top-3 neighbours with centred cosine ≥ 0.80 get a synonym edge.

- **Triple overlap:** weighted Jaccard similarity between the value sets of two texts.
- **Walk (HippoRAG-style):** Personalized PageRank from a text's values, $p = \alpha r + (1-\alpha) M p$ with $\alpha = 0.5$. Two texts are compared by the cosine of their walk distributions over value nodes.
- **Merged sector nodes:** differently spelled sector names are clustered by embedding into 12, 20 or 35 nodes; texts in the same node get +1. The clustering never sees test labels.

### 4.5 Project-document pipeline (Q4)

- **Current-system imitation:** split each document into ~170-word chunks (8.2 per project), retrieve the 3 closest chunks to a generic "describe the project" query, summarise them with the run's LLM, embed the summary.
- **Evidence form:** the run's LLM reads the whole document and fills in function, sector (from a fixed list of 8) and technologies, each with a supporting sentence from the text. Technologies are linked to a tree (family > language > framework).

## 5. Evaluation

**Metrics (Q1-Q3)**

- **Traps in top 10** (lower is better): share of traps among the first 10 results.
- **True matches in top 10** (higher is better): with 8.8 true matches per query, the ceiling is about 88%.
- **Match > trap** (higher is better): probability that a random true match outranks a random trap.
- **nDCG@10 (2/1/0):** true match 2, partial match 1, others 0.

**Weight selection.** $w$ and $\tau$ were chosen by 5-fold cross-validation on nDCG@10, with folds split by domain-function cell; each query is evaluated in the fold not used to pick its weight.

**Uncertainty.** 95% confidence intervals from 5,000 bootstrap resamples over the 83 cells.

**Random-order reference:** true match 1.1%, trap 6.5%, correct domain 11.4%.

## 6. Results

### 6.1 Q1: How common is the problem?

| Method | Traps in top 10 | Queries whose first result is a trap | True matches in top 10 | Match > trap |
|---|---|---|---|---|
| BM25 | 18.2% | 13.5% | 21.8% | 0.755 |
| E5, no instruction | 14.3% | 10.3% | 28.7% | 0.831 |
| E5, generic retrieval, query side | 15.2% | 10.3% | 29.3% | 0.830 |
| **E5, "similar projects", both sides (baseline)** | **14.1%** | **8.8%** | **29.9%** | **0.847** |
| E5, "don't match other domains", both sides | 13.9% | 9.6% | 29.1% | 0.841 |

The baseline confuses the domain in about 1.4 of every 10 results, more than twice the random rate. Describing the unwanted case in the instruction made no significant difference (−0.2 points [−0.7, +0.2]).

### 6.2 Q2: Does the domain help?

Differences are percentage points versus the baseline.

| Method | Traps in top 10 | Diff. | True matches in top 10 | Diff. |
|---|---|---|---|---|
| Baseline | 14.1% | | 29.9% | |
| Text + BM25 | 14.0% | −0.1 [−0.7, +0.4] | 30.8% | +0.9 [+0.3, +1.5] |
| Text + function score | 14.2% | +0.2 [0.0, +0.3] | 29.8% | |
| Function written into text † | 14.5% | +0.4 [−0.3, +1.2] | 30.0% | +0.1 [−0.8, +1.0] |
| Domain and function written into text | 9.9% | −4.2 [−5.2, −3.2] | 29.9% | 0.0 [−0.9, +0.9] |
| **Domain only written into text** † | **9.0%** | **−5.1 [−6.2, −4.1]** | **29.5%** | **−0.4 [−1.3, +0.5]** |
| Text + domain score | 8.5% | −5.5 [−6.6, −4.5] | 28.9% | −1.1 [−1.9, −0.1] |
| **Domain gate** | **7.0%** | **−7.1 [−8.5, −5.8]** | **28.8%** | **−1.1 [−2.3, +0.1]** |

† Added after the first results were seen.

- **The domain is what helps.** Adding the function did not reduce traps.
- **Writing the domain into the text is the most balanced option.** Traps drop by about a third with no significant loss of true matches, and the search infrastructure stays the same; only the embedding input changes.
- **The domain gate halves traps**, with a small downward trend in true matches.

**The domain weight is a trade-off.** A higher weight means fewer traps but more "same domain, different function" texts in the list. The last column counts only true matches as correct (all queries, no cross-validation).

| $w$ | Traps in top 10 | nDCG@10 (true matches only) |
|---|---|---|
| 0 | 14.1% | 0.365 |
| 0.1 | 12.4% | 0.366 |
| 0.25 | 10.5% | 0.365 |
| 0.5 | 8.5% | 0.353 |
| 1 | 6.8% | 0.323 |
| 2 | 5.8% | 0.290 |

If partial matches are also unwanted, $w \approx 0.25$ is a good choice: traps fall by a quarter and the true-match ranking is unchanged.

### 6.3 Q3: Does the graph help?

| Method | Traps in top 10 | Diff. | True matches in top 10 | Diff. |
|---|---|---|---|---|
| Triple overlap only | 11.3% | −2.8 [−4.8, −0.9] | 15.9% | |
| Walk only | 11.1% | −3.1 [−5.3, −0.9] | 16.7% | |
| Text + triple overlap | 12.9% | −1.1 [−1.7, −0.7] | 30.3% | +0.4 [−0.2, +1.0] |
| Text + walk | 12.5% | −1.6 [−2.1, −1.1] | 30.0% | +0.1 [−0.5, +0.8] |
| Text + merged sector node (12) † | 10.5% | −3.6 [−4.5, −2.8] | 30.1% | +0.2 [−0.5, +0.9] |
| Text + merged sector node (20) † | 10.0% | −4.0 [−5.0, −3.2] | 30.5% | +0.6 [−0.1, +1.3] |
| **Text + merged sector node (35)** † | **9.7%** | **−4.4 [−5.3, −3.5]** | **30.5%** | **+0.6 [−0.1, +1.4]** |

The domain score brought 3.9 points [3.1, 4.8] fewer traps than the raw graph walk. Adding the walk on top of the domain score did not help: cross-validation set the walk weight to 0 in all five folds.

**Diagnosis.** A graph can only link two texts through a shared node, and 87.6% of the 5,909 values appear in just one text.

![Share of pairs that share a node, by node type](../figures/fig3_shared_nodes.png)

Two problems stand out:

1. **Inconsistent names.** For pharma the LLM wrote `pharmaceutical`, `pharmaceuticals`, `drug discovery` and `chemistry`. Merging sector names into 35 nodes raised true matches with a shared node from 33.6% to 59.6%, while traps stayed at 2.7%.
2. **Technique nodes.** A shared technique does not separate true matches from traps (21.0% vs 21.9%).

### 6.4 Q3 follow-up: tuning the walk and hiding the domain

Section 6.3 was open to two objections: the walk was tested with a single setting, and the domain was stated openly in every text. These experiments (`03_graf_yuruyusu_testleri.ipynb`) close both gaps.

**Setup**

- **Tuning.** The restart probability $\alpha \in \{0.15, 0.3, 0.5, 0.7\}$, the synonym threshold $\in \{0.7, 0.8, 0.9\}$ and the walk weight were chosen by 5-fold cross-validation. In "domain score + walk" the walk weight could also be 0.
- **Fixed sector list.** The LLM chose the sector from a generic 30-item list (healthcare, banking and finance, cyber-security, energy, transport and logistics, ...) that is independent of the test labels; 31 off-list answers were mapped to the nearest item by embedding. The sector matched the true domain in 24% of texts with free text and 77% with the fixed list. Two list items ("earth observation", "robotics") are close to test domains.
- **Weak mask.** The LLM's domain terms and the PwC task names (486 terms) were replaced with `[MASK]` in all texts (3.5 terms per text on average).
- **Strong mask.** The LLM listed the words that give away the domain in each text; their union (5,240 terms) was removed from all texts (28.4 terms per text).
- **How hidden is the domain?** Measured by asking the LLM to pick one of the 11 domains:

| Text | Domain guessed correctly | "Can't tell" |
|---|---|---|
| Open | 86.3% | |
| Weak mask | 77.3% | 7.0% |
| Strong mask | 59.1% | 15.3% |

![Graph walk versus domain score as the domain is hidden](../figures/fig2_graph_vs_domain.png)

**Results** (differences versus each condition's own baseline)

| Condition | Method | Traps in top 10 | Diff. | True matches in top 10 | Diff. |
|---|---|---|---|---|---|
| Open text | Baseline | 14.1% | | 29.9% | |
| | Text + walk (tuned, free sector) | 12.3% | −1.8 [−2.3, −1.2] | 30.2% | +0.3 [−0.3, +0.9] |
| | Text + domain score (free sector) | 8.7% | −5.4 [−6.3, −4.4] | 28.7% | −1.2 [−2.0, −0.3] |
| | **Text + domain score (fixed list)** | **7.7%** | **−6.4 [−7.6, −5.3]** | **30.1%** | **+0.2 [−0.8, +1.2]** |
| | Domain gate (fixed list) | 6.7% | −7.4 [−9.1, −5.9] | 29.4% | −0.5 [−2.1, +0.8] |
| | Text + walk (tuned, fixed list) | 12.1% | −2.0 [−2.6, −1.4] | 30.4% | +0.4 [−0.2, +1.0] |
| Weak mask | Baseline | 21.3% | | 25.1% | |
| | Text + domain score (fixed list) | 12.6% | −8.7 [−10.3, −7.2] | 26.7% | +1.7 [+0.6, +2.9] |
| | Domain gate (fixed list) | 10.5% | −10.7 [−12.9, −8.8] | 25.8% | +0.8 [−0.8, +2.4] |
| | Text + walk (tuned, fixed list) | 15.8% | −5.4 [−7.0, −4.0] | 26.5% | +1.4 [+0.5, +2.4] |
| | Text + domain score + walk (fixed list) | 11.6% | −9.6 [−11.4, −7.9] | 26.4% | +1.4 [+0.2, +2.7] |
| Strong mask | Baseline | 21.7% | | 8.9% | |
| | Text + domain score (fixed list) | 14.2% | −7.6 [−9.1, −6.1] | 10.7% | +1.8 [+0.7, +2.9] |
| | Domain gate (fixed list) | 14.0% | −7.8 [−9.3, −6.2] | 10.7% | +1.8 [+0.6, +3.0] |
| | Text + walk (tuned, fixed list) | 18.6% | −3.1 [−4.6, −1.6] | 10.7% | +1.8 [+0.8, +2.9] |
| | Text + domain score + walk (fixed list) | 15.4% | −6.3 [−7.7, −5.0] | 11.1% | +2.2 [+1.2, +3.3] |

**Decision rule (set in advance).** If "domain score + walk" does not improve on the domain score alone with a confidence interval excluding zero, the walk is considered to add no value in this setup.

| Condition | Trap diff. | True-match diff. | Walk weight chosen |
|---|---|---|---|
| Open, free sector | 0.0 | 0.0 | 0 in 5 of 5 folds |
| Open, fixed list | 0.0 | 0.0 | 0 in 5 of 5 folds |
| Weak mask, free sector | −0.2 [−0.6, +0.2] | +0.5 [+0.1, +0.9] | 0.1 |
| Weak mask, fixed list | **−0.9 [−1.4, −0.4]** | −0.3 [−0.7, +0.2] | 0.1 |
| Strong mask, free sector | **+1.9 [+1.2, +2.6]** | +0.8 [+0.2, +1.4] | 0.1-0.25 |
| Strong mask, fixed list | **+1.3 [+0.8, +1.8]** | +0.4 [+0.1, +0.8] | 0.1 |

- **On open text the walk adds nothing**, even when tuned: cross-validation switched it off in every fold.
- **With the domain hidden, the walk still does not take the lead.** The weak mask shows a small 0.9-point gain. Under the strong mask the walk adds traps while adding a few true matches: a trade-off, not a gain. On its own, the walk brought 3.2-4.5 points more traps than the domain score in every condition.
- **Standardising values helps the domain score, not the walk.** The fixed list cut the domain score's traps from 8.7% to 7.7% and removed its 1.2-point true-match loss.
- **More node types make the walk worse.** With the fixed list, a walk over sector nodes only stayed at 9.1% traps; adding functions raised it to 10.5%, adding techniques to 12.7%. This confirms the 6.3 diagnosis. A sector-only walk is about the same as giving +1 to the same sector (9.6%).

**Reproduction note.** This run also re-ran the main experiment from scratch. Extraction cost ($0.094), shared-node rates (sector: 33.6% for true matches, 1.1% for traps) and per-function trap rates matched Sections 6.2, 6.3, 6.5 and 6.6. A few rates differ by a tenth of a point (e.g. text + domain score 8.7% instead of 8.5%). Differences in this section are against this run's own baseline.

### 6.5 Which functions are hardest?

| Function | Baseline | Text + domain score | Domain gate |
|---|---|---|---|
| Federated learning | 40% | 30% | 22% |
| Reinforcement learning | 21% | 9% | 9% |
| Optimisation | 19% | 14% | 11% |
| Explainability | 17% | 10% | 6% |
| Segmentation | 16% | 8% | 9% |
| Anomaly detection | 14% | 12% | 9% |
| Time series | 8% | 5% | 4% |

Techniques with distinctive, dense vocabulary (federated learning above all) overshadow the domain the most.

### 6.6 Robustness checks

- **Shuffle test.** When domain fields were shuffled across papers, traps rose to 15.0% and true matches fell to 25.0%. The gain comes from the content of the domain information.
- **Label check.** On the 99% subset whose text contains a keyword of its domain, results were almost unchanged.
- **First position.** With the domain score, queries whose first result is a trap fell from 8.8% to 5.6%. There is a cost: in 18 queries a true match replaced a trap at the top, while in 52 queries a true match at the top gave way to another text.

### 6.7 Q4: Where is the technology term lost in project documents?

This section returns to the system that motivated the study: long project documents are chunked, a RAG step retrieves a few chunks, an LLM summarises them and the summaries are compared by embedding. In practice, technology information such as ".NET" or "C#" seemed to vanish from the matching. The question is at which step, and whether an evidence-backed form avoids it. HippoRAG is evaluated here as a document similarity (STS) measure between projects, not as a question-answering system.

![Where the technology term is lost (run 1)](../figures/fig4_term_loss.png)

Share of the 128 documents that name their technology where the technology term (family, language or framework) is still present:

| Run | Summariser | Full document | 3 retrieved chunks | Summary | Architecture chunk retrieved |
|---|---|---|---|---|---|
| 1 | `gpt-oss-20b` | 100% | **12.5%** | **10.2%** | 26.6% |
| 2 | Gemini Flash-Lite | 100% | **15.6%** | **15.6%** | 31.2% |

For the 64 documents that only imply their technology, the term appears in 25% of full documents, in 0% of chunks and summaries in run 1, and in 4.7% of chunks and 1.6% of summaries in run 2.

- **The loss happens at retrieval, in both runs.** The generic query retrieved the Technical Architecture chunk for fewer than a third of the documents, so the summariser usually never saw the technology. Summarising added little (run 1: 12.5% → 10.2%) or nothing (run 2). The result held with a new document set and a different summariser.
- **No consistent difference between families.** In run 1's summaries: .NET 12.5%, Python 12.5%, Node.js 9.4%, Java 6.2%; in run 2: Python 25.0%, Node.js 21.9%, .NET 9.4%, Java 6.2% (32 explicit documents per family, so these shares are noisy).
- **Implied-technology documents:** the 25% in the raw text comes from the word "TypeScript" in the Node.js clues (16/64); the other families' language and framework names never appear. It drops to zero in chunks and summaries.
- **The embedding does not help either.** E5 reads only the first 512 tokens, so the architecture section falls outside its window. The tokenizer splits `.NET` into `▁ . NET`, `C#` into `▁C #`, `Node.js` into `▁No de . js`. Term similarities are compressed: C# ~ .NET 0.971, C# ~ Java 0.926, C# ~ PostgreSQL 0.889, so technologies are hard to tell apart in embedding space.

**Evidence form**

| Measure | Run 1 (`gpt-oss-20b`) | Run 2 (Gemini Flash-Lite) |
|---|---|---|
| True family among the listed families: explicit documents | 97.7% | 100% |
| True family among the listed families: implied documents | 96.9% | 98.4% |
| Only one family listed: explicit / implied documents | 19.5% / 46.9% | 53.1% / 75.0% |
| Sector correct | 88.0% | 98.4% |
| Technology values not linked to the tree | 6.9% | 2.2% |
| Evidence sentence found verbatim in the text: function / sector / technology | 89.6% / 92.2% / 72.6% | 93.8% / 96.4% / 63.7% |

The form captured the technology that the RAG summary lost, even for projects that never name it, by inferring the family from clues such as ORM or package-manager names. Two caveats. The accuracy measure is lenient: it counts as correct when the true family is among those the model listed. The model gave a single family in only 19.5% of explicit and 46.9% of implied documents, and extra families could lead to wrong matches. Evidence sentences are not always verbatim either: a quarter to a third of the technology evidence was paraphrased, so the evidence should be checked against the text in code.

**HippoRAG graph.** OpenIE produced 2,926 nodes, 6,745 triple edges and 759 synonym edges in run 1, and 2,578 nodes, 3,538 triple edges and 960 synonym edges in run 2; 76.6% and 77.7% of the nodes appear in a single document. Few shared nodes means few graph paths between projects, which may explain part of the weakness seen in 6.3-6.4. The most shared nodes are generic: sistem, React, Vue, MS SQL Server, proje yöneticisi, veritabanı, JWT.

**Matching comparison (run 2).** Every project is ranked against the other 191 under three definitions of a correct match: T1 same sector and function; T2 same function and back-end family; T3 same sector, function and family. nDCG@10, with the difference to the current system and its 95% bootstrap interval over (sector, function) cells:

| Method | T1 | T2 | T3 | T3 diff. vs current |
|---|---|---|---|---|
| BM25 (full text) | 0.858 | 0.482 | 0.596 | −0.002 [−0.045, +0.044] |
| E5, first 512 tokens | 0.974 | 0.447 | 0.704 | +0.107 [+0.067, +0.148] |
| E5, mean of chunks | 0.924 | 0.440 | 0.681 | +0.083 [+0.039, +0.129] |
| **Current system: summary of 3 retrieved chunks + E5** | **0.853** | **0.385** | **0.598** | |
| HippoRAG (PPR only) | 0.203 | 0.186 | 0.157 | −0.441 [−0.494, −0.382] |
| HippoRAG + chunk E5 (HippoRAG 2-like) | 0.871 | 0.452 | 0.660 | +0.062 [+0.013, +0.112] |
| Form, technology compared as text | 0.968 | 0.694 | 0.863 | +0.265 [+0.216, +0.317] |
| **Form + tree** | **0.968** | **0.650** | **0.849** | **+0.251 [+0.195, +0.312]** |
| Form + tree + LLM re-ranking (top 20) | | | 0.801 | +0.204 [+0.144, +0.268] |

Weights of combined methods were chosen by 5-fold cross-validation over cells. In the HippoRAG 2-like method the chunk-embedding weight was 4, the largest value on the grid, in all five folds. LLM re-ranking was run for T3 only, and the free Gemini quota allowed 76 of 192 queries; the other 116 keep the form + tree order. On those 76 queries alone:

| Method | nDCG@10 | MRR |
|---|---|---|
| Current system | 0.597 | 0.546 |
| HippoRAG 2-like | 0.674 | 0.623 |
| Form + tree | 0.850 | 0.828 |
| Form + tree + LLM re-ranking | 0.731 | 0.685 |

**What fills the top 10 (T3, average count per query).** Each query has 2 true matches.

| Method | True match | Same sector + function, other family | Only technology shared | Unrelated | True matches in top 10 | True matches after rank 50 |
|---|---|---|---|---|---|---|
| Current system | 1.78 | 2.62 | 0.06 | 0.24 | 88.8% | 0.3% |
| HippoRAG (PPR only) | 0.50 | 0.65 | 2.26 | 2.97 | 25.0% | 38.3% |
| HippoRAG 2-like | 1.84 | 2.76 | 0.10 | 0.15 | 91.9% | 0.0% |
| Form + tree | 1.99 | 2.51 | 0.10 | 0.02 | 99.5% | 0.0% |
| Form + tree + LLM re-ranking | 1.97 | 2.39 | 0.11 | 0.02 | 98.7% | 0.0% |

- **HippoRAG's errors are misses, not near-misses.** Its list is dominated by unrelated projects and projects that only share a technology node (mostly front-end or database names), while most true matches fall outside the top 50.
- **The current system's typical error is the one users complained about:** a project with the same sector and function but another back-end family (2.62 per query). The form keeps the true matches on top but still lists such projects next, since only 2 true matches exist per query.
- **LLM re-ranking hurt.** It saw only the short form cards (function, sector, technologies) and reordered already good rankings; some answers were also unparsable JSON and had to be retried.
- **The tree did not beat comparing the extracted technology names as text** (T2 0.650 vs 0.694). The extracted names are clean in synthetic documents, and the extra families the form sometimes lists earn partial credit in the tree.

Run 1 was lost before these results were printed (the Colab runtime disconnected and its cache was deleted); these numbers come from run 2 on Kaggle.

## 7. Discussion

**Why doesn't the instruction work?** An instruction steers what the vector emphasises, but the output is still a single number. With text dominated by technical terms this steering seems weak. Writing the domain explicitly, or scoring it separately, gives a much stronger signal.

**Why is the graph weaker than expected?** Graph methods assume that concepts appear under the same name across texts, and free-text extraction breaks this. But 6.4 shows that inconsistent naming is not the whole story: with a fixed sector list and a tuned walk, the walk still added nothing on top of the domain score. A likely reason: the domain is a single property that can be extracted directly from each text. Comparing that property directly is simpler and sharper than collecting the same information indirectly through a multi-step walk. What the walk adds are indirect links through other nodes, and these (technique nodes in particular) also connect traps.

**What can be said about HippoRAG?** This study does not show that HippoRAG is wrong in general. HippoRAG was built for question answering and multi-hop relations; the version here is an adaptation that compares the walk distributions of two texts. What can be said is this: **when the domain can be extracted from the text, openly or partly hidden, a HippoRAG-style Personalized PageRank walk added no improvement over using the extracted domain as a separate score or gate.** This held with tuned parameters and with sector names tied to a fixed list. Graph methods may still help when the domain can only be inferred from outside knowledge (e.g. a company name and that company's sector); that case was not tested.

**Why does technology get lost in project documents?** Section 6.7 shows the loss happens when RAG chooses which chunks to retrieve, not in the summariser. A generic query retrieves chunks that describe the project's purpose and leaves the architecture section behind. A bigger summarisation model or a better summary prompt will therefore not fix it. Either retrieve chunks with a separate query per field (not tested here), or read the whole document, as the form does. Leaving technology to the embedding is also weak, since E5 barely separates technology names and sees only the start of a long document. Technology should be extracted as a separate field and compared through a tree.

**Practical guide**

| Need | Choice |
|---|---|
| Improvement with minimal change | Write the domain into the text and re-embed |
| Best balance | Pick the sector from a fixed list and add a domain score |
| Wrong domain is unacceptable | Domain gate |
| Explainable results | Fixed-list sector: "both are in the same sector" |
| A graph is required anyway | Sector nodes only, from a fixed list; leave technique nodes out |
| Keep technology in long project documents | Extract an evidence-backed form from the full document and link technologies to a tree; don't rely on the RAG summary |

**Cost.** Extracting fields from 815 texts cost $0.094, about $0.0001 per text. A new text needs one LLM call; no LLM runs at matching time.

## 8. Limitations

- **Labels are automatic and noisy.** In 3 of 6 inspected remaining traps the LLM had given both texts the same or a very close domain. The real error rate may be lower than reported.
- **One text type.** Papers are English, AI-focused abstracts. Other languages and genres need their own validation.
- **Domain-function mapping was done by hand.** A different mapping could change the results.
- **Post-hoc analyses.** Rows marked † were added after the first results. The merged sector node's weight was not tuned (fixed at 1). The strong mask in 6.4 was added after the weak mask proved insufficient.
- **Masking is a blunt tool.** The strong mask also removes some words unrelated to the domain, so the baseline true-match rate drops from 29.9% to 8.9%. It approximates texts whose domain is only implied; it is not a test with real company names and client context.
- **Graph adaptation.** The walk is not the official HippoRAG implementation but an adaptation comparing the PPR distributions of two texts.
- **No outside knowledge.** Texts whose domain can only be inferred from a company name were not tested.
- **Section 6.7 is synthetic.** The project documents were written by an LLM and may be more regular than real ones. The two runs used different LLMs for the pipeline (`gpt-oss-20b`, then Gemini Flash-Lite), and in run 2 the same model family also generated the documents. LLM re-ranking covered 76 of 192 queries. The synthetic sets are not in the repository.
- **One model, one run.** One embedding model and one LLM were used. Many methods were compared, so small differences should be read with care.

## 9. Conclusion and next steps

Single-vector embeddings regularly confuse texts that do the same thing in different domains. An instruction did not fix this, but explicitly extracted domain information reduced it clearly: by about a third when written into the text, and by half when used as a filter. The graph could use the same information efficiently only once node names were standardised, and even with a tuned walk, a fixed sector list and hidden domain cues, the walk did not overtake scoring the domain directly. In this setup the domain does not need a graph; the gain comes from extracting it consistently and comparing it directly. The same principle holds for long project documents: technology information is mostly lost in the chunks RAG retrieves (from 100% to 12.5%), while an evidence-backed form extracted from the full document captures the true technology family in about 97% of documents (sometimes alongside other families).

**Next steps:** finish LLM re-ranking on all 192 queries (expected to confirm that it does not help); test per-field RAG queries; validate on real project documents with mentor labels; extend the fixed list into a sector tree; build a human-labelled trap set; build a set where the domain is only inferable from a company name and test graph methods there; repeat with other languages and embedding models.

## 10. Reproducing the results

```
02_ayni_islev_farkli_alan.ipynb         Main experiment (Q1-Q3)
02_ayni_islev_farkli_alan.csv           Main experiment results
03_graf_yuruyusu_testleri.ipynb         Main experiment + graph follow-ups (6.4)
03_graf_yuruyusu_testleri.csv           Results of 6.4
04_proje_eslestirme_terim_kaybi.ipynb   Q4: term loss and evidence form in Turkish project documents
04_proje_eslestirme_terim_kaybi.csv     Measured results of 6.7
01_oyun_benzerligi_sdr.ipynb            Pilot study (see Appendix)
01_oyun_benzerligi.csv                  Pilot study results
figures/                                README figures and the script that draws them
RAPOR.md                                Short report (Turkish)
requirements.txt                        Python packages
```

1. Open a notebook in Google Colab and select a **T4 GPU** runtime.
2. Add `OPENROUTER_API_KEY` under Colab Secrets and enable notebook access. Never put keys in the code. Notebook 04 is meant for Kaggle: turn on GPU T4 and internet, add `GEMINI_API_KEY` under Add-ons > Secrets and run it with Save Version > Save & Run All, so it keeps running in the background. If the free Gemini quota runs out, add the run's output as input to the next version and it resumes from its cache.
3. Run the cells in order. Data downloads automatically; LLM spending is capped by `LIMIT_USD`. `03_graf_yuruyusu_testleri.ipynb` takes about 30 minutes on a T4 and costs about $1. Notebook 04 uses the free Gemini tier (about 1,350 requests, so two to three days of free quota).

| Setting | Value |
|---|---|
| Embedding | `intfloat/multilingual-e5-large-instruct` (max 512 tokens) |
| LLM | `openai/gpt-oss-20b` on Groq via OpenRouter; Gemini Flash-Lite in run 2 of 6.7 |
| Random seed | 42 |
| $w$ values tried | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3 |
| Selected values | domain 0.5, domain gate 1.5, BM25 0.25, triple 0.1, walk 0.1 |

`02_ayni_islev_farkli_alan.csv` and the numbers in 6.1-6.3 come from the first version of the notebook. Notebook 03 was run end to end on Colab with a T4 on 31 December 2026; the numbers in 6.4 come from that run and reproduced the main experiment within a tenth of a point. LLM output can vary, so small differences are expected. The data is not stored in this repository.

## 11. References

1. Ostendorff, M., Blume, T., Ruas, T., Gipp, B., Rehm, G. (2022). [Specialized Document Embeddings for Aspect-based Similarity of Research Papers](https://arxiv.org/abs/2203.14541). JCDL.
2. Mysore, S., O'Gorman, T., McCallum, A., Zamani, H. (2021). [CSFCube: A Test Collection of Computer Science Research Articles for Faceted Query by Example](https://arxiv.org/abs/2103.12906). NeurIPS Datasets and Benchmarks.
3. Deshpande, A. et al. (2023). [C-STS: Conditional Semantic Textual Similarity](https://arxiv.org/abs/2305.15093). EMNLP.
4. Ethayarajh, K. (2019). [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512)
5. [multilingual-e5-large-instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct), model card.
6. Edge, D. et al. (2024). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130).
7. Jiménez Gutiérrez, B. et al. (2024). [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831). NeurIPS.
8. Jiménez Gutiérrez, B. et al. (2025). [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models](https://arxiv.org/abs/2502.14802). ICML.
9. Ramage, D., Rafferty, A. N., Manning, C. D. (2009). [Random Walks for Text Semantic Similarity](https://aclanthology.org/W09-3204.pdf). ACL-IJCNLP Workshop on Graph-based Methods for NLP.
10. [Papers with Code archive](https://huggingface.co/datasets/pwc-archive/papers-with-abstracts), CC BY-SA 4.0.
11. Ginzburg, D. et al. (2021). [Self-Supervised Document Similarity Ranking via Contextualized Language Models and Hierarchical Inference](https://arxiv.org/abs/2106.01186). Findings of ACL.

## Appendix: pilot study on video games

Before the main experiment, the same methods were tried on the Microsoft SDR video game set [11]: 90 queries, 800 expert-labelled similar games, 2,000 candidates. All texts come from one domain (games), so this study **does not** measure domain confusion.

*Hard Recall@10* is the share of correct answers whose name shares no word with the query that still appear in the top 10 (616 of the 800 labels).

| Method | nDCG@10 | Hard Recall@10 |
|---|---|---|
| BM25 | 0.413 | 0.232 |
| E5, no instruction | 0.418 | 0.227 |
| E5, generic instruction, query side | 0.444 | 0.247 |
| E5, generic instruction, both sides | 0.487 | 0.283 |
| **E5, task-specific instruction, both sides (baseline)** | **0.534** | **0.333** |
| Baseline + BM25 | 0.541 | 0.363 |
| Baseline + triple overlap | 0.543 | 0.362 |
| Baseline + walk | 0.534 | 0.359 |
| Triple overlap only | 0.334 | 0.153 |
| Walk only | 0.311 | 0.146 |

- **The biggest gain came from the instruction.** Using it on both sides added +0.042 [+0.023, +0.062] nDCG and making it task-specific +0.048 [+0.028, +0.067]. The same effect was much smaller in the main experiment.
- **Labels are incomplete.** 60% of the baseline's top-10 results were unlabelled, as were 76% and 78% of those from triple overlap only and walk only. Unlabelled results count as wrong, so graph methods may be underrated.
