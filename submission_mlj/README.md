# Submission to *Machine Learning* (Springer Nature)

Regular paper (not the ECML PKDD journal track). The journal's submission system
is SNAPP: <https://submission.springernature.com/new-submission/10994/3>.

Everything here except this README, Springer's files in `template/` and the
hand-written `MLJ_contribution_information_sheet.tex`, `cover_letter.tex` and
`submission_metadata.md` is generated from the paper sources in `../paper` by

```bash
python scripts/build_mlj_submission.py
```

Run it from the repository root. It needs TeX Live (pdflatex, bibtex, latexmk)
and the `pypdf` module. Edit `../paper`, not the generated files, and rebuild.
`submission_metadata.md` repeats the declarations, which the build script writes
into the manuscript; after changing them there, update it to match.

## Files to upload

| File | What it is | SNAPP item |
|---|---|---|
| `source_package.zip` | Flat LaTeX source: `manuscript.tex` (one file, bibliography pasted in), `references.bib`, `sn-jnl.cls`, `sn-apacite.bst`, `Fig1.pdf`–`Fig4.pdf` | Manuscript (LaTeX .zip) |
| `manuscript.pdf` | The manuscript compiled from exactly those files (48 pages: text and declarations to p. 41, then references) | Compiled PDF, if the form asks for one |
| `cover_letter.pdf` | One-page cover letter | Cover letter |
| `MLJ_contribution_information_sheet.pdf` | The journal's mandatory 1–2 page sheet | Upload as an additional file. SNAPP has no dedicated slot, and the cover letter mentions it |
| `ESM_1.pdf` | Online Resource 1: Appendices A–G (106 pages) | Supplementary material |
| `ESM_2.pdf` | Online Resource 2: technical supplement (154 pages); it opens with a table mapping each result of Appendix A to its number there | Supplementary material |

`abstract.txt` holds the abstract as plain text for the form (245 words). The
other form fields are in `submission_metadata.md`.

## How the build works

The appendices are typeset once, together with the main text, in a combined
document with the preprint's layout (`build/combined.tex`). That document fixes
every number, and Online Resource 1 is its appendix part.

Results, equations, figures and tables in the appendices are numbered within
their appendix (Proposition A.3, Table C.1), so a reader can see where a cited
result lives. The manuscript cites them by those numbers, and the build checks
that every label in the main text has the same number in the manuscript as in
the combined document.

The technical supplement numbers its own sections and results with an S
prefix (Section S3, Proposition S3.1), and opens with a table that maps the results of
Appendix A to their S numbers. It refers to the appendices and to the
main text through the combined document.

Differences from the preprint (`../paper/main_v2.pdf`):

- The abstract is shortened to the journal's 250 words (`paper/sections/abstract_mlj.tex`).
- References use the journal's author–year (APA) style.
- Run-in headings use the template's `\bmhead*`; the journal allows three levels of displayed headings.
- The four widest tables are set in landscape.
- One sentence at the end of the introduction says where the appendices are. A paragraph in Section 7.1 documents the use of language models, and each figure caption notes that the plotting code was written with a language model's help, as Springer Nature's AI policy asks.
- The main text cites two supplement items by their S numbers.
- Links that would point to a file outside the submission are removed from the Online Resources.
- The template's Declarations are added, including the AI declaration.
