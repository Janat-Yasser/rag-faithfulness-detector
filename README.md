<p align="center">
  <a href="https://janat-yasser.github.io/rag-faithfulness-detector/">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/pictures/hero-phone.svg">
    <img src="docs/pictures/hero.svg" width="880" alt="Says who? A fact checker for AI answers. A long strip of printed text marked with a pen. The speed of light in a vacuum is 150,000 kilometers per second: the number is struck out in red and 299,792 written above it. It has defined the meter since 1983: underlined in green, with a tick. Light is the fastest thing in the universe: a wavy blue line, and the note no source says so.">
  </picture>
  </a>
</p>

<p align="center">
  <a href="https://github.com/Janat-Yasser/rag-faithfulness-detector/actions/workflows/ci.yml"><img src="https://github.com/Janat-Yasser/rag-faithfulness-detector/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
</p>

<p align="center">
  <a href="https://janat-yasser.github.io/rag-faithfulness-detector/"><b>Try it live</b></a> &nbsp;&nbsp;
  <a href="#type-and-watch">See it work</a> &nbsp;&nbsp;
  <a href="#the-hard-test">The hard test</a> &nbsp;&nbsp;
  <a href="#four-questions">How it decides</a> &nbsp;&nbsp;
  <a href="#what-still-fools-it">What fools it</a>
</p>

An AI that answers from documents (people call this RAG) can still get them wrong. This checker takes its answer apart, claim by claim, and marks it the way a fact checker marks a page:

- a **straight line** under what a source backs,
- a **wavy line** under what no source says,
- a **strike** through what a source contradicts, with the source's version written above.

No AI model does the checking. It's word statistics and a few rules, so every mark comes with a reason you can read. It runs offline, in Python or entirely in your browser.

## Type, and watch

[![Typing in the app: 299,792 becomes 150,000 and is struck out, with the source's number above it. A made-up sentence gets a wavy line](docs/factcheck.gif)](https://janat-yasser.github.io/rag-faithfulness-detector/)

Change a number, swap a name or make something up. The marks follow while you type, and pointing at a claim lights up the sentence it was checked against.

## The hard test

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/pictures/test-phone.svg">
    <img src="docs/pictures/test.svg" width="880" alt="The hard test. Fifty sentences the checker had never seen, marked like an exam. Same fact in new words, which should be accepted: 19 of 25 accepted. One name swapped, which should be caught: 24 of 25 caught. Together 43 of 50, circled in red. The first version got 23 of 50. On the easy test, where true sentences are copied word for word, that same version had scored 100 percent.">
  </picture>
</p>

The easy test has 125 claims, and most of the true ones are copied from the source word for word. Any checker that compares words does well on it: the first version got every single one right. So I wrote a harder one, with true sentences in new words and false ones where a single name is changed. The first version dropped to 23 out of 50.

The hard test was written before today's rules existed, and never used to tune them. That makes **86%** the honest number, and the 98.4% on the easy test the one to ignore. Every mistake is listed in the app, and a click opens it in the checker.

## Four questions

For every claim, the checker finds the sentence in the sources that is closest to it, and asks:

1. **Is it close enough?** If nothing in the sources looks like the claim, no source says so.
2. **Do the numbers agree?** A year has to match exactly. "About 300,000" may be a little off.
3. **Is one word standing in another one's place?** That's how it catches "the speed of light in *water*".
4. **Does one of them say no?** "Is" against "is not", "largest" against "smallest".

A sentence in completely new words can still pass, if its numbers all match and it shares enough of the words that matter.

## What still fools it

- **Synonyms.** "Little moons" for "small moons" looks like a swapped word.
- **A "no" that changes nothing.** "*No* star is closer" means the same as "the nearest star", but it looks like a contradiction.
- **Contradictions made of ordinary words.** "At the outer edge" against "at the center" gets through.

A model that understands sentences would handle these. Plugging one in behind the same `judge()` function, and comparing it on the hard test, is the next step.

The demo knows 25 short texts about space, and nothing else.

## Try it

[**Open it in your browser**](https://janat-yasser.github.io/rag-faithfulness-detector/), or open `faithfulness_audit_app.html` from the folder. For the Python version:

```bash
pip install -r requirements.txt
python main.py        # finds sources, checks every answer, writes outputs/REPORT.md
pytest
```

The browser version is the same checker written again in JavaScript. On all 225 claims of the three test sets, both give the same label. `pytest` checks this for the hard test, if you have Playwright installed.

## Under the hood

<details>
<summary><b>The steps and the rules</b></summary>

```mermaid
flowchart LR
  Q[Question] --> R[TF-IDF retriever<br/>top 3 passages]
  A[Generated answer] --> S[Split into claims]
  R --> E[Best evidence sentence<br/>per claim]
  S --> E
  E --> J{judge}
  J -->|similar, numbers agree,<br/>no swap, no negation| OK[Backed by a source]
  J -->|numbers differ / word swapped /<br/>opposite meaning| X[Contradicts a source]
  J -->|nothing close enough| U[Not in any source]
```

Signals, in `src/faithfulness.py`: TF-IDF similarity; number checks (exact for years, 5% tolerance for hedged figures like "about 300,000"; numbers inside names like "Voyager 1" are skipped); whole-word negation and opposite pairs; a word-alignment **substitution check**; and **number-anchored support**, so paraphrases that keep the facts count as backed.

After changing the page's template or the data, rebuild the browser app with `python build_app.py`.

</details>

<details>
<summary><b>All the results</b></summary>

![The results page of the app: 86% on the held-out set, 98.4% on the benchmark, the confusion matrix, and every sentence of the held-out set it gets wrong](docs/results.png)

| | v1 (original) | v2 (current) |
|---|---|---|
| Benchmark: binary accuracy | 100% | 98.4% |
| Challenge set A: overall | 24% | 76% |
| **Challenge set B (held out): overall** | **46%** | **86%** |
| Paraphrases accepted (B) | 80% | 76% |
| Name swaps caught (B) | 12% | 96% |

v1 was a word-overlap test: it rejected paraphrases and accepted almost any swapped name. v2 also fixes three bugs that let false claims through or flagged true ones: years matched within 2% (1989 accepted for 2012), numbers in names counted as facts, and substring negation (the "no" in "known").

Retrieval: recall@3 = 1.0, MRR = 0.98. The questions were written from the documents, so that's optimistic too.

</details>

<details>
<summary><b>The data</b></summary>

- `data/corpus.json`: 25 short documents on astronomy and space physics, in original wording from well-established facts.
- `data/generated_answers.json`: 100 answers, 4 per question. One is faithful; three each carry one labelled problem: a wrong **number**, a **made-up** sentence, or a **contradiction** ("largest" for "smallest", a negation).
- `data/challenge_set.json` (A) and `data/challenge_set_b.json` (B, held out): a faithful paraphrase and a one-name swap per fact.

</details>

<details>
<summary><b>The survey this goes with</b></summary>

Companion project to "A Systematic Review of Key Retrieval-Augmented Generation (RAG) Systems" (Oche, Folashade, Ghosal & Biswas, 2025), sections 6.3 (RAGAS-style groundedness), 7.2.3 (hallucination) and 7.5.4 (mitigations). RAGAS asks an LLM whether each claim is entailed by the retrieved context; this is a transparent, offline stand-in for that judge. Because the hallucinations are injected deliberately, there's exact ground truth to measure against, which a real LLM's free-form output can't give you.

Limitations beyond the checker itself: the retriever is TF-IDF rather than a dense encoder (a drop-in change in `src/retriever.py`), and claims are split by sentence rather than by a real atomic-fact extractor.

</details>

<details>
<summary><b>Project layout</b></summary>

```
main.py                       full pipeline
src/retriever.py              TF-IDF retriever
src/faithfulness.py           the checker (judge + reasons)
src/challenge.py              held-out challenge sets
src/evaluate.py, report.py    metrics, charts, REPORT.md
app_template.html, build_app.py   the browser app and its build
faithfulness_audit_app.html   built app (GitHub Pages)
fonts/                        Source Serif 4, Public Sans (OFL)
tests/                        pytest suite
```

The pictures on this page are drawn by `docs/draw/draw.mjs`. The ticks and crosses come from `outputs/challenge_b_metrics.json`.

</details>

© 2026 Janat Yasser. All rights reserved. See [LICENSE](LICENSE).
