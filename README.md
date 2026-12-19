# arabic-retrieval-lab

What is Arabic text normalisation actually worth? This repo answers with numbers: a BM25 retrieval
harness over the ArQuAD Arabic reading-comprehension set, with every normalisation rule behind its own
switch so its contribution can be measured instead of assumed.

Runs offline after a 1 MB download, in about 7 seconds, with no model and no API key.

## Data

ArQuAD dev split, an expert-annotated Arabic machine reading comprehension dataset
(`RashaMObeidat/ArQuAD`, MIT-licensed repository, data distributed for research and evaluation only).
The file is Windows-1256 encoded, which is why the loader decodes it explicitly.

| | |
| --- | --- |
| passages (retrieval corpus) | 399 |
| questions | 1,596 |
| words in the corpus | 41,101 |
| mean passage length | 103 words |
| answers found verbatim in the gold passage | 1,590 (99.6%) |

The dataset is **not redistributed here**: its licence grants research and evaluation use and forbids
redistribution. `arabic_retrieval_lab.cli` downloads it at run time and keeps the converted file out of
version control.

## Method

Each configuration is a pair of normalisers, one for the documents and one for the queries, so a
mismatch between the two sides can be measured directly. BM25 scores passages; the harness reports
recall@1/5/10, MRR@10 and answer-in-context@1/5, with 95% bootstrap intervals and paired bootstrap
tests against the raw baseline.

| configuration | rules applied |
| --- | --- |
| Raw text | whitespace and punctuation only |
| Diacritics + tatweel | remove harakat and the elongation character |
| + alef, ya, digits | unify alef forms, alef maqsura to ya, Arabic-Indic digits to ASCII |
| + stopwords | remove a 60-word Arabic stoplist |
| + light stemmer | strip one common prefix and one suffix |
| + ta marbuta | map ta marbuta to ha |
| Queries only | documents raw, queries fully normalised |

## Results (1,596 questions, 399 passages)

| configuration | R@1 | R@5 | R@10 | MRR@10 | Ans@1 |
| --- | --- | --- | --- | --- | --- |
| Raw text | 0.731 | 0.922 | 0.945 | 0.816 | 0.744 |
| Diacritics + tatweel | 0.753 | 0.934 | 0.955 | 0.833 | 0.766 |
| + alef, ya, digits | 0.762 | 0.945 | 0.963 | 0.843 | 0.774 |
| + stopwords | 0.761 | 0.946 | 0.965 | 0.843 | 0.774 |
| + light stemmer | **0.798** | **0.973** | **0.982** | **0.874** | **0.809** |
| + ta marbuta | 0.760 | 0.945 | 0.963 | 0.842 | 0.773 |
| Queries only | 0.675 | 0.890 | 0.922 | 0.768 | 0.686 |

95% confidence intervals for recall@1: raw [0.710, 0.753], basic [0.733, 0.774], orthographic
[0.742, 0.783], stopwords [0.740, 0.782], stemmer [0.779, 0.819], ta marbuta [0.739, 0.781],
queries only [0.652, 0.697].

Paired bootstrap against raw text: +0.022 (basic), +0.031 (orthographic), +0.029 (stopwords),
+0.067 (stemmer), +0.029 (ta marbuta), -0.056 (queries only). All p < 0.001.

![Recall at k](results/figures/recall-at-k.png)

![What each rule is worth](results/figures/recall-at-1.png)

### What the numbers say

1. **The full pass plus the light stemmer is worth 6.7 points of recall@1** (0.731 to 0.798) and 6.5
   points of answer-in-context@1 (0.744 to 0.809). That is the whole result: on Arabic, normalisation
   is not hygiene, it is a retrieval feature.
2. **Normalising the queries but not the documents is worse than doing nothing**: recall@1 drops 5.6
   points below raw. A pipeline that normalises at query time and forgets the index is silently
   degrading every search, and nothing in the logs would show it.
3. **Two popular rules earn nothing here.** The stoplist changes recall@1 by -0.1 points and the ta
   marbuta mapping by -0.2, both inside noise. Each is extra code and an extra way to collide two
   different words, for no measured gain.
4. **Diacritics and tatweel alone deliver a third of the total gain** (+2.2 of +6.7 points), which
   matters if you can only ship one rule.

## Limits

- ArQuAD is 399 short Modern Standard Arabic passages from Wikipedia-style text. Enterprise Arabic,
  news archives and support tickets are longer, noisier and often dialectal.
- The questions were written by annotators with the passage in front of them, so they share vocabulary
  with it. Real user queries share less, and lexical retrieval will look worse on them.
- BM25 only: no embeddings, no cross-encoder, no reranker. The comparison is between normalisation
  rules, not between retrieval architectures.
- The stemmer is a light affix stripper, not a morphological analyser. A real analyser (AraBERT
  tokeniser, Farasa, MADAMIRA) could do better or worse; this repo does not test that.
- The rules were chosen with these results in view. There is no held-out split, so the ranking of the
  rules is a description of this corpus, not a guarantee on another one.
- Dialectal Arabic (Egyptian, Gulf) is not represented at all, and that is where most Arabic social
  and customer text lives.

## Reproduce

```bash
python -m pip install -e .
python -m arabic_retrieval_lab.cli   # downloads ArQuAD, about 7 s, writes results/
python -m pytest -q                   # 32 tests, all offline
```

## Layout

```
src/arabic_retrieval_lab/
  data.py       download, Windows-1256 decoding, passage and question building
  normalize.py  one switch per Arabic normalisation rule, plus the light stemmer
  bm25.py       Okapi BM25
  metrics.py    recall, MRR, answer containment, bootstrap intervals and paired tests
  evaluate.py   the seven configurations and the result payload
  figures.py    the two charts above
  cli.py        entry point
tests/          32 pytest tests
results/        metrics.json and the figures
```

## Licence

MIT for the code. ArQuAD is not included and keeps its own licence, which permits research and
evaluation use only.
