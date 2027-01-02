# Same function, different domain: why embedding search matches the wrong projects

A project-matching system kept pairing projects that only *sounded* alike: route optimisation for a mine next to performance optimisation for a web app, a .NET project next to a Java one. This repository tells the story of finding out why, and what fixes it.

**In one minute**

1. **The mistake is real and common.** A strong embedding model puts a "same function, wrong domain" result in about 1 of every 7 top-10 slots. Telling the model not to do this does not help.
2. **Naming the domain explicitly fixes most of it.** Let an LLM read each text and write down its domain; comparing that directly halves the mistake.
3. **A knowledge graph (HippoRAG) is not the answer here.** It was tested carefully, tuned, and stress-tested with hidden domains. It never beat the simple direct comparison, and the reason is structural: most graph nodes belong to a single text.
4. **In long project documents, the technology is lost before the LLM ever sees it.** The retrieval step picks the wrong chunks, so ".NET" reaches the summary in only 10–16% of documents. Reading the whole document into an evidence-backed form keeps it in almost all of them, even when the technology is never named.
5. **The final test confirms it.** Matching 192 projects on sector, function and technology, the evidence form scored 0.85 nDCG@10 against 0.60 for the current system. HippoRAG alone scored 0.16 and lost most true matches. Adding an LLM re-ranker on top did not help. See [Chapter 6](#6-the-final-test-does-the-new-pipeline-match-projects-better).

---

## 1. The question

Whether two projects are "similar" depends on what you care about. Two projects can share a technique and still be useless to each other: *anomaly detection for hospitals* and *anomaly detection for network security* use similar words, but a team looking for related past work wants the same **domain**, the same **function**, and often the same **technology**.

A single embedding vector mixes all of these into one number. The working hypothesis was simple: **when the technical vocabulary is strong, it drowns out the domain and the technology.** The experiments below test that hypothesis step by step, first on research papers (where labels exist at scale) and then on project documents like the ones the real system matches.

## 2. Is the problem real?

**Setup.** 815 research-paper abstracts from 11 domains and 15 functions. For every paper, the other papers are either a *true match* (same domain, same function), or a *trap* (same function, different domain), among others. A good search should put true matches on top and traps at the bottom.

**What happened.** The baseline, `multilingual-e5-large-instruct`, placed traps in **14.1%** of its top-10 results, more than twice what random order would give. Rewriting the instruction as "do not match other domains" changed almost nothing (13.9%). Typical errors: *federated learning for traffic* matched with *federated learning for cyber-security*; *anomaly detection in security* matched with *anomaly detection in medicine*.

So the problem exists, and it cannot be prompted away.

## 3. The obvious fix: say the domain out loud

If the vector hides the domain, take the domain out of the vector. An LLM read each abstract and wrote down its domain, without being shown the test's domain list. Three ways of using it were tried:

- writing it in front of the text and re-embedding: traps fall to **9.0%**;
- scoring it separately, with the sector chosen from a fixed list: **7.7%**;
- dropping candidates from other domains: **7.0%**.

True matches stayed where they were (about 29–30% of the top 10). Writing the function in as well did not help; the **domain** is what was missing.

![Wrong-domain results in the top 10, by method](figures/fig1_trap_rate.png)

*Grey: text-only search. Orange: graph methods. Blue: methods that use the domain extracted by an LLM.*

## 4. Would a knowledge graph do better?

Graph-based retrieval such as [HippoRAG](https://arxiv.org/abs/2405.14831) is a natural candidate: extract entities and relations, link texts through shared concepts, and walk the graph with Personalized PageRank. If two projects are related through a chain of concepts, a graph should find it where an embedding cannot.

Here HippoRAG was used as a **document-similarity measure** (how close are two texts), not as a question-answering system. The walk started from one text's concepts and the texts it reached most were its matches.

**First result: a small gain.** The graph walk cut traps only from 14.1% to 12.5%, far less than the direct domain score.

**Why so weak? Because texts rarely meet in the graph.** Two texts can only be connected through a node they share, and **87.6%** of the extracted values appeared in just one text. Where nodes were shared, they were often the wrong kind: a shared *technique* connected traps as often as true matches.

![Share of pairs that share a node, by node type](figures/fig3_shared_nodes.png)

**Was the graph given a fair chance?** Two objections were tested in a follow-up:

- *"The walk was not tuned."* Its restart probability, synonym threshold and weight were tuned by cross-validation. On top of the domain score, cross-validation switched the walk off in all five folds.
- *"The domain is too easy to read off the text; a graph shines when it is hidden."* Domain words were removed from every text, lightly and then heavily. The walk still never overtook the direct domain score; under heavy masking it added more traps than it removed.

![Graph walk versus domain score as the domain is hidden](figures/fig2_graph_vs_domain.png)

**Conclusion of this part.** When the domain can be read from the text, even partly, extracting it and comparing it directly is simpler and sharper than collecting the same signal through a graph walk. This does not say HippoRAG is bad at what it was built for (multi-hop question answering); it says that for *document similarity* in this setting, the graph adds no value over the extracted fields.

## 5. Back to the real system: where does ".NET" disappear?

The original complaint was about project documents: long Turkish documents are split into chunks, a RAG step retrieves a few chunks, an LLM summarises them, and summaries are compared by embedding. Projects built on .NET kept being matched with Java or Python projects.

**Setup.** 192 synthetic Turkish project documents (8 sectors × 8 functions × 4 back-end families: .NET, Java, Python, Node.js), each about 2,400 tokens. The technology appears only in the *Technical Architecture* section. In a third of the documents it is never named at all, only implied by clues like "NuGet packages", "deployed on IIS" or "Maven dependencies". The whole experiment was run twice, with different document sets and different LLMs.

**The technology is lost at retrieval, not at summarisation.** The generic "describe the project" query rarely retrieved the architecture chunk, so the summariser usually never saw the technology. This held in both runs.

![Where the technology term is lost](figures/fig4_term_loss.png)

**The embedding would not save it either.** E5 reads only the first 512 tokens, so the architecture section of a long document falls outside its window, and technology names sit very close together in its space (C# is almost as close to Java as to .NET).

**The fix: read the whole document into a form with evidence.** An LLM reads the full text and fills in function, sector (from a fixed list) and technologies, each with a supporting phrase copied from the text. Technologies are then linked to a small tree (family > language > framework) so that "ASP.NET Core" and "Entity Framework" both count as .NET. The sector came out right in **98.4%** of documents, and the true technology family was captured in almost every document, including those that never name it:

![When the technology is only implied, the form still recovers it](figures/fig5_implied_tech.png)

Two honest caveats: the form sometimes lists an extra family next to the right one, and about a third of technology "evidence" is paraphrased rather than copied, so evidence should be checked in code.

## 6. The final test: does the new pipeline match projects better?

Finding the technology is not the goal in itself; matching the right projects is. The last experiment ranks all 192 projects against each other under three definitions of a good match (same sector + function; same function + technology; same sector + function + technology) and compares, by nDCG@10:

- the current system (RAG summary + embedding),
- HippoRAG and a HippoRAG 2-like variant (graph walk combined with chunk embeddings),
- form + technology tree,
- form + technology tree + LLM re-ranking of the top 20 (for the strictest definition).

**The form wins clearly.** Under the strictest definition (same sector, function and back-end family), form + tree reached an nDCG@10 of **0.85**, against **0.60** for the current system. The gain is largest exactly where the original complaint was: matching on technology and function, the current system scored 0.39 and the form 0.65.

![Matching projects on sector, function and technology](figures/fig6_matching.png)

**HippoRAG on its own fails, and the diagnosis shows why.** As a similarity measure, the graph walk scored 0.16. It does not merely rank true matches a little lower: only a quarter of them reach its top 10, and over a third end up after rank 50. What it returns instead are projects that share a *technology node*, and the most shared nodes are generic ones such as React, Vue, MS SQL Server, "project manager" or "database". These connect projects, but not in the way that matters for matching. The HippoRAG 2-like variant, which adds chunk embeddings to the walk, scored 0.66. That beats the current system, but chunk embeddings alone scored 0.68, and cross-validation gave the embedding the largest allowed weight in every fold: the gain comes from the embedding, not the graph.

![Where each method leaves the true matches](figures/fig7_where_matches_end.png)

**Two results were unexpected, and both are informative.**

- *LLM re-ranking made things worse.* On the 76 queries the free quota allowed, re-ranking the top 20 with an LLM lowered nDCG@10 from 0.85 to 0.73. The LLM saw only the short form cards and reshuffled good orderings; the structured score was already the better judge.
- *The technology tree did not beat plain comparison of the extracted names.* Comparing the technology strings by embedding did as well (0.86). In these synthetic documents the extracted names are already clean, and the form sometimes adds an extra family, which the tree then rewards. The tree may still matter on messier real documents, but this set does not show it.

A side finding: simply embedding the first 512 tokens of the document (0.70) beat the current RAG + summary pipeline (0.60). The summary step loses more than it adds.

## 7. What this means in practice

| If you need… | Do this |
|---|---|
| A quick improvement | Write the domain into the text before embedding |
| The best balance | Pick the sector from a fixed list and add it as a separate score |
| No wrong-domain results at all | Drop candidates from other domains |
| Technology to survive in long documents | Extract an evidence-backed form from the full document; do not rely on the RAG summary |
| Better project matching | Compare the form fields directly; an extra LLM re-ranking step was not worth it here |
| A graph anyway | Use sector nodes from a fixed list only; leave technique nodes out |

Cost is small: field extraction for 815 abstracts cost $0.094, and no LLM call is needed at matching time.

## 8. Limits

- Paper labels are automatic and noisy, and the papers are English AI abstracts only.
- The project documents are synthetic and generated by an LLM, so they are more regular than real ones; numbers there are best read as an upper bound.
- LLM re-ranking covered 76 of 192 queries because of the free API quota.
- The graph is an adaptation of HippoRAG for document similarity, not the official implementation, and texts whose domain can only be inferred from outside knowledge (e.g. a client's name) were not tested.
- One embedding model was used throughout.

## 9. Repository

```
02_ayni_islev_farkli_alan.ipynb        Is the problem real, and does the domain fix it? (Chapters 2-4)
03_graf_yuruyusu_testleri.ipynb        Giving the graph a fair chance (Chapter 4)
04_proje_eslestirme_terim_kaybi.ipynb  Project documents and the final test (Chapters 5-6)
01_oyun_benzerligi_sdr.ipynb           Pilot study on video games
*.csv                                  Measured results of each notebook
figures/                               Figures and the script that draws them
docs/detailed-results.md               Every table, setting, check and reference
RAPOR.md                               Short report in Turkish
```

Notebooks 02 and 03 run on Google Colab with a T4 GPU and an `OPENROUTER_API_KEY` in Colab Secrets (about 30 minutes and $1). Notebook 04 runs on Kaggle with a `GEMINI_API_KEY` in Add-ons > Secrets using the free Gemini tier; it caches every LLM call and resumes the next day if the daily quota runs out. Full settings are in [docs/detailed-results.md](docs/detailed-results.md#10-reproducing-the-results).
