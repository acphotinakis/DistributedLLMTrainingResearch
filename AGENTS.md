<!-- FOR AI AGENTS - Human readability is a side effect, not a goal -->
<!-- Managed by agent: keep sections and order; edit content, not structure -->
<!-- Last updated: 2026-11-30 | Last verified: 2026-11-30 -->

# AGENTS.md

**Precedence:** the **closest `AGENTS.md`** to the files you're changing wins. Root holds global defaults only.

## Commands
> Source: Build & Verification tooling for LaTeX and TeX Live 2026

<!-- AGENTS-GENERATED:START commands -->
| Task | Command | ~Time |
|------|---------|-------|
| Verify Page Count | grep "Output written on" latex-papers/draft/paper.log | ~1s |
| Audit Margins | grep "Overfull" latex-papers/draft/paper.log \|\| true | ~1s |
| Compile Draft | cd latex-papers/draft && pdflatex -interaction=nonstopmode paper.tex | ~3s |
| Compile BibTeX | cd latex-papers/draft && bibtex paper | ~1s |
<!-- AGENTS-GENERATED:END commands -->

## Workflow
1. **Target Lane**: Active working draft is `latex-papers/draft/paper.tex`. Do not edit `latex-papers/final/` unless explicitly instructed.
2. **Page Budget**: The paper must compile to **strictly 6 to 8 pages** in 11pt single-column (`paper.pdf`). Currently at exactly 8.0 pages.
3. **Margins**: Zero overfull `\hbox` warnings allowed. Wrap code tokens with `\allowbreak` and format tables with `\small`.
4. **Citations**: Never output raw bracket strings like `[cite: X]`. All citations must use `\cite{...}` referencing `latex-papers/draft/ref.bib`.
5. **Section Headings**: Must strictly follow course rubric: `Introduction`, `Review of Parallelization Methods`, `Summaries of Techniques/Methodologies`, `Scope, critique and challenges`, `Conclusion`.

## Boundaries

### Always Do
- Verify `paper.log` page count and overfull boxes after modifying LaTeX files.
- Keep Abstract (6–8 lines) and Conclusion (6–8 lines) concise.
- Focus strictly on systems, 5D parallelism ($DP \times TP \times PP \times SP \times EP$), Mist (EuroSys '25), and PGCS (IEEE TNSE '26).
- Use conventional commit format: `type(scope): subject`.
- **Changelog:** Track revisions in commit messages.

### Ask First
- Changing course rubric section titles or LaTeX documentclass settings.
- Adding new papers outside the approved syllabus or expanding scope beyond training systems.
- Modifying `latex-papers/final/` or deleting historical draft iterations.

### Never Do
- Never permit the paper to exceed 8 pages or spill onto Page 9.
- Never invent citations or omit BibTeX keys.
- Never edit files outside the repository.

## Scoped AGENTS.md (MUST read when working in these directories)
<!-- AGENTS-GENERATED:START scope-index -->
<!-- AGENTS-GENERATED:END scope-index -->
