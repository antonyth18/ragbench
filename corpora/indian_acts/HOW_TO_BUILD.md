# Building the Indian bare Acts corpus

This folder becomes the bundled sample corpus. It needs:

```
corpora/indian_acts/
  corpus.yaml
  docs/<act>.txt
  questions.jsonl
```

## 1. Pick the Acts

Choose 3 to 5 Acts with different styles, for example:

- Right to Information Act, 2005 (short, procedural)
- Consumer Protection Act, 2019 (long, many definitions)
- Information Technology Act, 2000 (technical terms)
- Indian Contract Act, 1872 (old drafting style, illustrations)

Download the PDFs from https://www.indiacode.nic.in/ and note the page URL of each
for `corpus.yaml`.

## 2. Convert each PDF to text

Install a PDF library for this one-off step (it is not a ragbench dependency):

```bash
pip install pypdf
python -c "import sys, pypdf; print('\n'.join(p.extract_text() for p in pypdf.PdfReader(sys.argv[1]).pages))" rti.pdf > docs/rti_act_2005.txt
```

Then open each text file and clean it by hand:

- remove repeated page headers, footers and page numbers;
- keep section headings like `7. Disposal of request.` on their own line
  (the section-aware chunker will rely on them);
- keep footnotes only if you want them searchable.

Use lower-case file names without spaces: the file stem is the `doc_id`.

## 3. corpus.yaml

```yaml
name: indian_acts
description: Selected Indian central Acts as published on India Code.
source: >
  India Code (https://www.indiacode.nic.in/). Texts converted from the official
  PDFs; page headers and footers removed. List each Act with its URL here.
```

## 4. Write gold questions

Aim for 40 to 60 questions, tagged with a `type`:

- `lexical`: uses the Act's own words.
- `paraphrase`: asks in everyday language; the Act's wording is different.
- `definition`: asks what a term means under the Act.
- `multi_section`: the answer needs two passages (give two gold entries).

Write the question first, then find and quote the passage that answers it.
Do not reword questions after looking at results, or the study is no longer fair.

Check the file after every few questions: `ragbench validate corpora/indian_acts`.
