# Demo rehearsal log

Written for the team. It records what was actually run, and says plainly what was not. **No human rehearsal has been held yet**: the runs below were made by the author on one Windows machine to measure time and test failures, not to practise speaking. The three timed run-throughs by people, with roles, still need to be done and logged here.

## Automated timed runs (command: `python scripts/demo.py --auto`, offline)

| date | where | what | time | result |
|---|---|---|---|---|
| 2026-11-15 | the author's laptop, project folder | first full run | about 77 s | ran, 10 steps |
| 2026-11-15 | the author's laptop, project folder | second full run, after fixing the refusal step | about 75 s | ran |
| 2026-11-15 | fresh clone, new virtual environment | Phase 7 fresh-clone check | about 66 s | output identical to `docs/demo/transcript.txt` |
| 2026-11-15 | fresh clone of the final Phase 8 commit | final check | 61 s | output identical to `docs/demo/transcript.txt` (0 differing lines) |

Most of the time is loading the retrieval index and the embedding model, not the steps. A spoken run with pauses will take longer; time it with people.

## Failure drills (done by the author, 2026-11-15, on the fresh clone)

| drill | what was done | what happened | what to say and do |
|---|---|---|---|
| network off | the demo sets `HF_HUB_OFFLINE=1`; the embedding weights come from the local cache | the demo ran with no network call (the log shows the Hub was not contacted) | nothing: it works offline once the weights are cached. On a new machine, download the weights once beforehand |
| graph file missing | moved `ahis_graph.json` away | the demo stopped at once with the file name and `python scripts/build_graph.py`, exit code 2, no traceback | run the build command (seconds), or show the transcript |
| predictions missing | moved `predictions.csv` away | stopped with the file name and the unzip instruction | unzip `predictions_phase3_pinned.zip`; never regenerate it (D-26) |
| retrieval index missing | moved `embeddings.npy` away | stopped with the file name and `python scripts/build_index.py` | the index takes minutes to rebuild, so copy it from the Drive backup or show the transcript |
| fallback only | `docs/demo/transcript.txt` | the full output of a real run, all 10 steps | read it step by step with `docs/DEMO.md` |

The files were put back after each drill and the final run matched the transcript.

## Not done (needs people or the day-of machine)

- Three timed run-throughs by the team, with who speaks and who types for each step, the time limit and what went wrong.
- A slow-laptop drill, and a run on **the machine that will be used on the day** with its exact Python and packages (`python` and `py` can differ), the data files in place, other programs closed, screen size and font size checked.
- Each person running and explaining any step. A second person who can drive the demo.
- A backup of the data and artifacts on a second device.
- The demo's numbers against the report line by line by a second reader (the automated checks in `tests/test_phase7_numbers.py` and `tests/test_headline_numbers.py` cover the figures, not the spoken words).

## Log of human run-throughs

| date | who spoke | who typed | time | what went wrong | fix |
|---|---|---|---|---|---|
| | | | | | |
