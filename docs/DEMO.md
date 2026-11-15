# AHIS demo: script, expected output and fallbacks

Written for whoever presents or reruns the demo. About ten minutes. Real NASA ASRS data only, no LLM, no paid service, no network once the model weights are cached (D-15, D-36).

```
python scripts/demo.py            # step by step, Enter between steps
python scripts/demo.py --auto     # no pauses
python scripts/demo.py --list     # the steps
python scripts/demo.py --only graph,check
python scripts/demo.py --acn 2068551 --no-planner --save docs/demo/transcript.txt
```

A full saved run is in `docs/demo/transcript.txt`. It was produced on a fresh clone and the fresh run matched it line for line (D-36). A fresh run on another machine can differ only where the model is machine dependent, which the demo does not use (it reads the pinned predictions file, D-26).

## Before you start

The demo reads these files. They are not in git (`data/` is ignored), so each is rebuilt by a command or copied from the shared Drive folder. If one is missing the demo stops at once and prints which one and the command that builds it; it does not show a traceback.

| File | What it is | How to get it | Time |
|---|---|---|---|
| `data/interim/asrs_clean.csv` | cleaned ASRS reports (51,322) | `python scripts/load_asrs.py --raw-dir data/raw/asrs --out data/interim/asrs_clean.csv`, after the manual download in `docs/data_download_guide.md`; or the Drive copy | minutes |
| `data/processed/labels/labels_long.csv` | out-of-fold reader labels | `python scripts/label_corpus.py`; or the Drive copy | about a minute |
| `data/processed/graph/ahis_graph.json` | knowledge graph (49 labels) | `python scripts/build_graph.py` | seconds |
| `data/processed/assistant/meta.csv`, `embeddings.npy` | retrieval index | `python scripts/build_index.py`; or the Drive copy | several minutes on CPU |
| `data/processed/forecast/predictions.csv` | the pinned Phase 3 predictions | unzip `predictions_phase3_pinned.zip` (do **not** regenerate: the gradient-boosting rows differ across machines, D-26) | seconds |
| the MiniLM weights | `sentence-transformers/all-MiniLM-L6-v2`, about 90 MB | the first run on a machine needs the internet once (`python scripts/ask.py "test"` with `HF_HUB_OFFLINE=0`); after that the demo runs offline | once |

The demo sets `HF_HUB_OFFLINE=1`, so on a machine that has never downloaded the weights step 2 onward will fail. Download them once beforehand.

Setup on a new machine: `python -m venv .venv`, activate it, `pip install -r requirements.txt` (about 6 minutes, torch is large), `python -m pytest -q` (more than 600 tests: about 1 minute with no data files, the data-dependent ones skip; about 3 minutes with them), then the demo. The demo itself takes about 70 seconds in `--auto` mode, mostly loading the index.

## The script

For each step: what to say, what the audience should notice, what can go wrong.

**1. One real report and the labels the reader gives it.** Say: "This is a real report. The reader here is a plain TF-IDF classifier; its labels are out-of-fold, so it has never seen this report in training. Next to them are the analysts' own codes." Notice: they overlap but differ, and the analysts' codes are noisy too. If it fails: the labels file is missing; use `--only graph,...` to skip the step.

**2. A graph question.** Say: "Fatigue and workload: the assistant finds a path with A* over a graph of label co-occurrence and names the reports behind it." Notice: "associated with", the number of supporting reports, the line "not proof of causation". If it fails: the graph file is missing; `python scripts/build_graph.py`.

**3. A forecast.** Say: "A forecast is only ever shown with its base rate and a caveat. We show the control models that do not use the text signal." Notice: probabilities of 18% and 23% next to a base rate of 23%, and "only slightly above chance". It never ranks series. If it fails: the pinned predictions file is missing or does not match its checksum.

**4. A report question.** Say: "Each report is cited by ACN, with its similarity. Reports pass a filter that uses the analysts' codes." Notice: the label filter means every cited report carries the label in the analysts' codes.

**5. Refusals.** Say: "No forecast for Alaska, because there is no viable series there (D-19). And it will not rank regions by danger." Notice: each refusal has a reason code.

**6. A causal question.** Say: "We asked 'does staffing cause workload problems?'. It does not say yes or no to causes; it says what it can show, how often they appear together." Notice: association wording, and no causal claim.

**7. The citation check.** Say: "A separate checker compares every cited report with the analysts' codes. Report citations pass because the filter uses the same codes, so that is not an achievement. The graph citations are the real test: here none of the three shown for fatigue and workload is in the analysts' codes. Across the 30 test questions 72% of graph citations were." Notice: we show a failing check on purpose. In the dev hand-check the codes and a reading of the narrative differed on 30% of claims, so 'not supported' means 'not in the codes'.

**8. The negative result.** Say: "This is the experiment the project was built to run. Adding the text signal to raw report counts did not help. Every interval contains zero." Notice: we report it as a negative result; the test could only see large effects (109 positives).

**9. A known failure.** Say: "A question about a satellite hitting a spacecraft has no answer in aviation reports, but the assistant returns drone reports because they are similar enough. We found this on the dev set and did not patch it, because the rules were frozen before the test." Notice: failures are listed, not hidden (`docs/results/phase5_assistant.md`).

**10. The planner (optional).** Say: "A small constraint solver picks up to five series-months to investigate under limits. The limits are made up and the score is a rule; there is no ground truth." Notice: it is a method demonstration, not a risk ranking. Leave it out with `--no-planner` if time is short.

## If a step fails

- A step that raises prints a one-line message and the demo goes on; use `--only` to rerun one step.
- If the laptop, the files or the index fail altogether, show `docs/demo/transcript.txt`: it is the complete output of a real run, with the expected text for every step.
- Answers come from fixed templates over retrieved evidence. Nothing is generated, so a question outside the ones above can be refused; that is the intended behaviour, not a crash. Questions that the assistant is known to handle are in `configs/assistant_questions/` (dev set; the test set is spent).

## Do not say

"Forecasts predict", "the model finds causes", "strongest or weakest region", "validated planner", "nobody has done this" (we say "we found no prior work that..."). Do not claim the Transformer cannot beat TF-IDF: the fair re-run is pending (D-27).
