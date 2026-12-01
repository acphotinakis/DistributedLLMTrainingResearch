# **Paper compliance audit**

Does not fully conform yet

Strong overall foundation

I read the supplied writing and project-guidance documents, inspected `paper.tex` and `ref.bib` , and performed an actual LaTeX compilation.

**My assessment: The paper is structurally strong and follows most of the prescribed academic writing style. However, there are several specific compliance issues that should be corrected before submission.** The most important remaining issue is that the bibliography has not been successfully compiled and verified.

I have not modified any files.

## **1. Source documents and rules reviewed**

I reviewed all five principal guidance documents:

| Document          | What it establishes                                                                         |
| ----------------- | ------------------------------------------------------------------------------------------- |
| `style.md` | Academic technical prose, sentence construction, abstract, conclusion, scientific precision |
| `latex.md` | IEEEtran configuration, page limits, tables, margins, compilation                           |
| `evidence-map.md` | Authoritative sources and exact empirical metrics                                           |
| `citations.md` | Approved bibliography, citation integrity, academic originality                             |
| `SKILL.md` | Project-wide requirements, section headings, workflow, verification                         |

I also read the pasted Markdown, which reproduces the citation, LaTeX, and writing requirements.

The requirements are consistent in their overall objectives:

1. Write in the style of peer-reviewed distributed systems research.
2. Use simple, precise technical English.
3. Preserve mathematical and empirical accuracy.
4. Write original prose rather than copying research papers.
5. Maintain the required IEEEtran single-column format.
6. Keep the paper between 6 and 8 pages.
7. Use valid BibTeX citations.
8. Maintain the prescribed paper structure.

The relevant requirements are documented in the supplied style, layout, citation, and evidence guides.&#x20; 

style.md

latex.md

latex.md

evidence-map.md

**One limitation:** `SKILL.md` also requires consulting the repository's root `AGENTS.md` and the official CSCI 652 course rubric. Those two documents were not included among the accessible uploads, so I cannot certify compliance with requirements that might appear exclusively in them.

## **2. Detailed compliance results**

### **A. Academic writing style**

Mostly compliant

| Requirement                                  | Result                        | Assessment                                                                                                 |
| -------------------------------------------- | ----------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Peer-reviewed systems research style         | Pass                          | Appropriate technical vocabulary and analytical framing                                                    |
| Simple English                               | Partial                       | Some sentences are unnecessarily dense                                                                     |
| Technical precision                          | Mostly pass                   | Terminology is generally appropriate                                                                       |
| Mathematical accuracy                        | Requires further verification | Equations are present, but not every derivation has been independently checked against the original papers |
| Grammar                                      | Mostly pass                   | Generally professional                                                                                     |
| Smooth transitions                           | Pass                          | Logical progression between major sections                                                                 |
| Avoid excessive adjectives                   | Pass                          | No significant problem                                                                                     |
| Avoid unnecessary short sentences            | Partial                       | Some isolated short statements could be integrated                                                         |
| Sentence length of approximately 1–1.5 lines | Partial                       | Several sentences exceed two lines                                                                         |
| Original writing                             | Not fully verifiable          | Cannot establish originality without comparing against the source research papers                          |

**My observations:**

The paper generally sounds like a distributed systems research paper rather than an introductory essay.

For example, the discussion of PGCS appropriately emphasizes WAN synchronization, hierarchical parameter servers, and spanning-tree optimization.

The discussion of Mist appropriately emphasizes memory offloading, multi-stream scheduling, symbolic profiling, and hierarchical optimization.

However, some paragraphs are excessively dense.

For example, the four-part explanation of PGCS's architectural contributions contains several long sentences with multiple technical concepts.

I would improve readability without removing technical content.

The goal should be precision, not simplification at the expense of technical accuracy.

### **B. Title and abstract**

Compliant

**Title**

Current title:

*Distributed Training of Large Language Models: Architectures, Parallelism, and Communication Challenges*

* Word count: 11.
* Required: 10–15 words.
* Describes the paper accurately.
* Appropriate academic tone.

**Abstract**

Pass

The abstract contains exactly 90 words.

It also satisfies all four prescribed content requirements:

| Required element                          | Present? |
| ----------------------------------------- | -------- |
| Memory-Compute Wall                       | Yes      |
| Compute, memory, communication trade-off  | Yes      |
| Mist and PGCS                             | Yes      |
| Parallelism aligned with network topology | Yes      |

I also inspected the compiled PDF.

The abstract occupies seven rendered lines, satisfying the 6–8-line requirement.

It is self-contained, does not announce the paper's sections, and communicates the research topic at an appropriate level for a computer science audience.

I would leave it unchanged.

### **C. Conclusion**

Structurally compliant

The conclusion occupies six rendered lines.

It addresses:

* Hardware-software co-design.
* Topology-aware parallelism.
* Fault recovery.
* Communication overlap.
* Future coordination challenges.

It also presents a synthesis of Mist and PGCS rather than merely repeating their individual conclusions.

There is, however, one technical wording issue worth addressing.

Current wording:

> data parallelism exhausts memory capacity, tensor parallelism saturates interconnect latency, and pipeline parallelism introduces idle bubbles.

This is too categorical.

Data parallelism replicates model states and can exceed available device memory, but it does not inherently exhaust memory in every configuration. Similarly, tensor parallelism introduces latency-sensitive communication rather than universally saturating interconnect latency.

I recommend refining this sentence while preserving the six-line conclusion.

### **D. IEEEtran and LaTeX formatting**

Partial compliance

I checked the actual LaTeX source.

| Requirement                            | Result  |
| -------------------------------------- | ------- |
| IEEEtran document class                | Pass    |
| 11pt font                              | Pass    |
| Journal format                         | Pass    |
| Single-column layout                   | Pass    |
| Forbidden packages                     | Pass    |
| Standard section commands              | Pass    |
| `tabularx` tables                      | Pass    |
| Table captions above tables            | Pass    |
| Compact table notes                    | Partial |
| `\arraystretch{1.15}` | Fail    |
| Long identifiers wrapped appropriately | Partial |

The document class is correct:

```
\documentclass[11pt,journal,compsoc,onecolumn]{IEEEtran}
```

None of the four forbidden packages ( `geometry` , `titlesec` , `biblatex` , or `biber` ) appears in the source.

**The main formatting issue is table spacing.**

The guidelines explicitly require:

```
\small
\renewcommand{\arraystretch}{1.15}
```

Your tables currently use:

```
\renewcommand{\arraystretch}{1.05}
```

and:

```
\renewcommand{\arraystretch}{1.0}
```

This should be corrected to the prescribed value.

There are four tables in the current source, and all have captions above them.

### **E. Required paper structure**

One heading discrepancy

The skill document specifies these exact section headings:

| Required heading                      | Current paper                         | Result           |
| ------------------------------------- | ------------------------------------- | ---------------- |
| Introduction                          | Introduction                          | Pass             |
| Review of Parallelization Methods     | Review of Parallelization Methods     | Pass             |
| Summaries of Techniques/Methodologies | Summaries of Techniques/Methodologies | Pass             |
| Scope, critique and challenges        | Scope, Critique, and Challenges       | Fail             |
| Conclusion                            | Conclusion                            | Pass             |
| References                            | IEEE bibliography                     | Not yet verified |

The discrepancy is:

Required:

```
\section{Scope, critique and challenges}
```

Current:

```
\section{Scope, Critique, and Challenges}
```

Although the meaning is identical, the project instructions explicitly specify exact rubric headings.

I recommend changing it to the prescribed wording.

The paper's general organization is otherwise appropriate.

### **F. Citation integrity and bibliography**

Compilation verification incomplete

I inspected `ref.bib` directly.

It contains 11 bibliography entries.

All 11 citation keys used in `paper.tex` exist in the supplied bibliography.

The four approved core references are present:

| Reference   | BibTeX key                                      | Status |
| ----------- | ----------------------------------------------- | ------ |
| Mist        | `Zhu_2025` | Valid  |
| PGCS        | `ParallelGradientComputationandSynchronization` | Valid  |
| Duan et al. | `duan2024efficienttraininglargelanguage` | Valid  |
| Zeng et al. | `ZENG2025100174` | Valid  |

Additional references cover ZeRO, GPipe, Megatron-LM, AdamW, and sequence-parallelism systems.

Other checks:

* No raw `[cite: X]` placeholders.
* No fabricated citation keys detected.
* All `\cite{...}` keys resolve to entries in the supplied `.bib` file.
* Bibliography style is `IEEEtran`.
* Bibliography database is `ref`.

However, there is an important outstanding problem.

**BibTeX compilation has not been verified.**

The environment has `pdflatex` , but does not have the `bibtex` executable available.

Consequently, the generated PDF contains unresolved citation placeholders ( `[?]` ) and does not contain a completed bibliography.

This means I cannot certify that the references will fit on Page 8.

The correct final verification must include:

```
cd latex-papers/draft

pdflatex -interaction=nonstopmode paper.tex
bibtex paper
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```

Then inspect `paper.log` and `paper.blg` for unresolved references and missing entries.

## **3. Actual compilation results**

I did run `pdflatex` against your uploaded `paper.tex` .

**Compilation results**

LaTeX compilation

Successful

Page count

# **8**

Overfull `\hbox` warnings

0 detected

Undefined citations

Present

Completed bibliography

Unverified

This was a pdflatex-only build. It is not the completed BibTeX compilation pipeline.

The eight-page result is encouraging.

However, the bibliography has not yet been incorporated into that build. Consequently, the eight-page result cannot establish that the fully compiled submission will remain within the page limit.

This is particularly important because the project explicitly prohibits spilling onto Page 9.

## **4. Evidence and scientific integrity**

Requires source-level verification

The evidence map specifies several metrics that must be preserved.

I checked the paper's structure and the relevant benchmark tables against the evidence map.

The important values include:

| Subject                    | Required evidence                  |
| -------------------------- | ---------------------------------- |
| LLaMA-3.1 405B             | 30.84M GPU hours, 16, 000 H100 GPUs |
| Production MFU             | 38–41%                             |
| PGCS physical validation   | 72.25 to 32.93 minutes             |
| PGCS simulated training    | 3, 213 to 435 days                  |
| Mist symbolic profiling    | 1.79% runtime error                |
| Mist memory prediction     | 2.10% peak memory error            |
| Mist evaluation speedup    | Greater than 100, 000×              |
| ZeRO-3 communication ratio | 1.5×                               |

These values are represented in the supplied evidence map.&#x20; 

evidence-map.md

One important qualification: I have not been given the original Mist, PGCS, and survey PDFs or the underlying research notes in this upload set.

Therefore, I can verify consistency against the evidence map, but cannot certify every empirical statement against its original research publication.

I would also pay particular attention to the ZeRO-3 derivation and the assumptions behind its 1.5× communication-volume ratio. The paper correctly qualifies this as an idealized communication-volume comparison rather than a guaranteed runtime penalty.

## **5. Prioritized corrections**

Here is the order in which I would address the outstanding issues.

## **Required before submission**

1. **Complete BibTeX compilation.**

   Resolve all citations and generate the actual bibliography.
2. **Verify the final page count.**

   Confirm that the bibliography does not push the document to Page 9.
3. **Correct the exact section heading.**

   Use `Scope, critique and challenges` .
4. **Standardize table spacing.**

   Change all table `\arraystretch` values to `1.15` .
5. **Refine the technical wording in the conclusion.**

   Avoid categorical claims about DP and TP limitations.

## **Recommended improvements**

1. Review sentences exceeding two rendered lines.
2. Check technical claims against the original Mist and PGCS publications.
3. Check that every table and equation is introduced and interpreted in the surrounding prose.
4. Verify that the four core references receive sufficient comparative analysis.

## **6. Final verdict**

My assessment is that the paper is **close to satisfying the supplied requirements, but it is not yet submission-ready**.

The strongest aspects are the abstract, overall organization, technical focus, analytical discussion, and eight-page preliminary compilation.

The remaining problems are relatively focused rather than requiring a complete rewrite.

I would not recommend rewriting the entire paper. That would introduce unnecessary risk to the page budget and potentially damage sections that are already working well.

**My recommended next step:** Perform a narrowly scoped compliance revision of `paper.tex` , preserving the existing technical content and structure, then run the complete LaTeX/BibTeX verification pipeline. The final acceptance criterion should be an eight-page PDF with a completed bibliography, zero unresolved citations, and zero overfull boxes.

No. The paper follows several of the reference documents’ structural conventions, but it does **not yet fully conform to their writing guidance**. Its main style issues are dense sentences, repeated use of abstract systems language, and some claims stated more strongly than their context supports.

I read all five files in the [references directory](/Users/acphotinakis/dev/distributed_training_of_llms/.agents/skills/dtl-latex-report/references): `style.md` , `latex.md` , `citations.md` , `evidence-map.md` , and `verification.md` . I treated your earlier instruction to defer the 6–8 page limit as still in effect.

The most consequential writing issues are:

* **Some sentences are too dense for the requested simple style.** For example, the four-phase lifecycle is compressed into one long sentence at [line 140](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:140). The PGCS architecture description at [line 212](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:212) and the ZeRO-3 setup at [line 282](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:282) also ask readers to process many terms and qualifications at once. These are good candidates for splitting while retaining the technical details.

* **Some phrasing is unnecessarily abstract or repetitive.** The trade-off introduction describes “balancing a multi-variable tension across three fundamental performance axes” at [line 75](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:75); “balancing three performance concerns” would be clearer. Phrases such as “analytical mechanics, ” “operational vectors, ” and “structural scalability barriers” recur where more concrete language would work.

* **A few sentences still read awkwardly.** In the forward-pass description at [line 62](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:62), the long modifier chain makes it unclear what “terminating” refers to. At [line 142](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:142), “stall at the latency tail of the straggler device” could simply say that ranks wait for the straggler.

* **Some claims need more measured language.** The abstract’s [“We show”](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:47) can suggest the paper establishes a general result, although this is a review of other systems. In the Mist description, [“eliminates peak memory spikes”](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:252) and the \(10^5\times\) statement at [line 254](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:254) should identify the specific measured effect and comparison. These points matter under the references’ precision and evidence rules, not just as prose preferences.

* **The abstract is above the style guide’s approximate word range.** It is about **95 words**, compared with the stated approximately 70–90 words. It contains the requested problem, trade-off, systems, and synthesis. Whether it meets the separate **6–8 rendered-line** requirement needs a visual check of the current PDF.

* **The conclusion has the requested themes but needs a rendered-line check.** It covers co-design, topology, communication, and recovery at [line 336](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:336). Some wording is still imprecise—for example, “tensor parallelism saturates interconnect latency.” Its 6–8-line requirement cannot be established reliably from the source alone.

* **The comparison is present but could be more analytical.** The [Mist–PGCS synthesis](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:288) is a useful addition. It could more directly compare each system’s assumptions and evidence before discussing a hypothetical combination. The style guide says not to introduce speculative architectures; the current combination is labeled hypothetical, but the safest interpretation is to keep it brief and clearly separate from demonstrated results.

There are also a few literal presentation mismatches in the reference files:

* The requested exact heading is `Scope, critique and challenges`; the manuscript currently uses [“Scope, Critique, and Challenges”](/Users/acphotinakis/dev/distributed_training_of_llms/latex-papers/draft/paper.tex:260). That is a capitalization and punctuation mismatch with the stated rule.
* The tables use `tabularx`,  `\small`, and captions above the tables, but their `\arraystretch` values are **1.0 or 1.05**, rather than the `1.15` specified in `latex.md`. Whether to change them should be assessed visually because it affects layout.
* The manuscript uses the required IEEEtran class and BibTeX commands, and its lists are predominantly inline. The title is within the requested 10–15-word range.
* The source-only verifier found that citation keys and structural references resolve, but flagged five bibliography records for lacking a locator such as a DOI or URL. That warning calls for inspection; it does not mean those citations are invalid.

The reference documents themselves also contain stale or questionable statements. For example, `evidence-map.md` calls the PGCS percentages “speedups, ” whereas the manuscript correctly labels them as **time reductions**. Its suggested asymptotic Ring AllReduce notation is also less precise than the current qualified discussion. I would not change correct manuscript wording solely to match those entries.

The most recent temporary build from our prior pass had no unresolved citations or overfull-box warnings, but I have **not visually inspected the current PDF** for line counts, float placement, or table readability. I made no edits in this review.
