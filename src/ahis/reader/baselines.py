"""Non-LLM baselines for the Phase 1 F1 table. All are fit on the TRAIN split only.

1. PrevalenceBaseline - predicts the k most frequent labels per axis for every report (k = the
   average number of labels per report on that axis in train, rounded). The floor: anything that
   cannot beat this has learned nothing about the narrative.
2. KeywordBaseline    - hand-written keyword rules per label (KEYWORDS below). Written from domain
   knowledge before any eval-set report was read; not tuned on dev or eval.
3. TfidfBaseline      - TF-IDF (word 1-2 grams) + one-vs-rest logistic regression per axis. The
   decision threshold per axis is tuned on the VAL split (micro F1); primary_problem takes the
   single highest-scoring label because ASRS codes exactly one.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .data import AXES

# Axes where ASRS almost always codes at least one label (< 0.3% empty on the full pull), so a
# model that predicts nothing is always wrong; these fall back to their single best label.
NONEMPTY_AXES = {"anomaly", "contributing_factor", "primary_problem"}
SINGLE_LABEL_AXES = {"primary_problem"}


class PrevalenceBaseline:
    name = "prevalence"

    def fit(self, gold_train: list[dict[str, set[str]]]):
        self.pred = {}
        for axis in AXES:
            counts = Counter(lab for g in gold_train for lab in g[axis])
            k = 1 if axis in SINGLE_LABEL_AXES else max(1, round(np.mean([len(g[axis]) for g in gold_train])))
            self.pred[axis] = {lab for lab, _ in counts.most_common(k)}
        return self

    def predict(self, narratives: list[str]) -> list[dict[str, set[str]]]:
        return [{ax: set(self.pred[ax]) for ax in AXES} for _ in narratives]


# Lower-case regex fragments; a label fires if any fragment matches (word-boundary at the start).
_CF_KEYWORDS = {
    "Aircraft": ["malfunction", "fail", "inop", "fault", "mechanical", "leak", "warning light", "caution light"],
    "Airport": ["taxiway", "signage", "construction", "runway light", "airport", "ramp"],
    "Airspace Structure": ["airspace", "class b", "class c", "class d", "sector boundary", "tfr", "restricted area"],
    "ATC Equipment / Nav Facility / Buildings": ["radar outage", "navaid", "vor ", "ils .{0,10}(out|inop)",
                                                 "frequency outage", "scope", "eram", "stars "],
    "Chart or Publication": ["chart", "jeppesen", "notam", "approach plate", "published"],
    "Company Policy": ["company policy", "company procedure", "dispatch"],
    "Environment - Non Weather Related": ["glare", "sun ", "darkness", "noise", "congest"],
    "Equipment / Tooling": ["tool", "torque wrench", "ground equipment", "tug", "gpu"],
    "Human Factors": ["i forgot", "i missed", "my mistake", "i failed", "should have", "fatigue",
                      "distract", "complacen", "workload"],
    "Incorrect / Not Installed / Unavailable Part": ["wrong part", "incorrect part", "not installed", "part number"],
    "Logbook Entry": ["logbook", "log book", "write.?up", "maintenance log"],
    "Manuals": ["manual", "amm", "fom", "qrh"],
    "MEL": ["mel", "deferr", "minimum equipment list"],
    "Procedure": ["procedure", "checklist", "sop"],
    "Software and Automation": ["fmc", "fms", "autopilot", "automation", "software", "vnav", "lnav", "autothrottle"],
    "Staffing": ["staffing", "short.?staffed", "understaffed", "combined position", "overtime"],
    "Weather": ["weather", "thunderstorm", "turbulence", "icing", "imc", "visibility", "gust", "wind", "snow",
                "rain", "fog", "ceiling"],
}

KEYWORDS = {
    "anomaly": {
        "Aircraft Equipment": ["malfunction", "fail", "inop", "fault", "leak", "warning light", "caution light",
                               "eicas", "ecam", "hydraulic", "generator"],
        "Airspace Violation": ["class b", "class c", "class d", "restricted area", "tfr", "prohibited area",
                               "airspace violation", "without (a )?clearance into"],
        "ATC Issue": ["frequency congestion", "controller error", "controller workload", "incorrect clearance",
                      "atc error"],
        "Conflict": ["tcas", "resolution advisory", "traffic alert", "nmac", "near miss", "near mid", "conflict",
                     "loss of separation"],
        "Deviation - Altitude": ["altitude deviation", "overshot", "overshoot", "busted", "crossing restriction",
                                 "assigned altitude", "altitude excursion"],
        "Deviation - Speed": ["speed restriction", "overspeed", "vmo", "mmo", "speed deviation"],
        "Deviation - Track / Heading": ["heading deviation", "off course", "wrong heading", "track deviation",
                                        "lateral deviation", "course deviation"],
        "Deviation / Discrepancy - Procedural": ["checklist", "procedure", "clearance", "far ", "did not comply",
                                                 "without authorization", "regulation"],
        "Flight Deck/Cabin/Aircraft Event": ["smoke", "fumes", "odor", "fire", "flight attendant", "injur",
                                             "medical", "passenger"],
        "Ground Event / Encounter": ["pushback", "push back", "tug", "ground equipment", "wingtip", "struck",
                                     "vehicle", "fod", "tail strike"],
        "Ground Excursion": ["excursion", "departed the runway", "off the runway", "veered", "ran off"],
        "Ground Incursion": ["incursion", "hold short", "crossed .{0,20}runway"],
        "Inflight Event / Encounter": ["turbulence", "wind ?shear", "terrain", "gpws", "unstabilized",
                                       "unstable approach", "bird", "wake", "icing", "fuel"],
    },
    "contributing_factor": _CF_KEYWORDS,
    "primary_problem": _CF_KEYWORDS,
    "human_factor": {
        "Communication Breakdown": ["readback", "read back", "misunderst", "miscommunicat", "did not hear",
                                    "garbled", "blocked", "stepped on", "language"],
        "Confusion": ["confus", "unsure", "not sure", "misinterpret"],
        "Distraction": ["distract", "attention was"],
        "Fatigue": ["fatigue", "tired", "sleep", "exhaust", "long day", "duty day"],
        "Human-Machine Interface": ["display", "interface", "button", "wrong mode", "mode", "selected the wrong"],
        "Physiological - Other": ["sick", "ill ", "hypoxi", "dizz", "nause", "headache"],
        "Situational Awareness": ["situational awareness", "lost track", "did not realize", "didn't realize",
                                  "unaware", "not aware", "did not notice", "didn't notice"],
        "Time Pressure": ["rush", "hurr", "time pressure", "behind schedule", "on.?time", "expedite"],
        "Training / Qualification": ["training", "trainee", "new hire", "first time", "inexperience",
                                     "unfamiliar", "qualif"],
        "Troubleshooting": ["troubleshoot", "qrh", "diagnos", "reset"],
        "Workload": ["workload", "busy", "saturat", "heavy traffic"],
    },
}


class KeywordBaseline:
    name = "keyword_rules"

    def __init__(self, keywords: dict | None = None):
        kw = keywords or KEYWORDS
        self.patterns = {ax: {lab: re.compile(r"\b(?:" + "|".join(frags) + ")") for lab, frags in labs.items()}
                         for ax, labs in kw.items()}

    def fit(self, gold_train: list[dict[str, set[str]]]):
        """Only learns the label frequency order, used to break ties and as the empty fallback."""
        self.order = {ax: [lab for lab, _ in Counter(l for g in gold_train for l in g[ax]).most_common()]
                      for ax in AXES}
        return self

    def _hits(self, text: str, axis: str) -> Counter:
        return Counter({lab: len(p.findall(text)) for lab, p in self.patterns[axis].items() if p.search(text)})

    def predict(self, narratives: list[str]) -> list[dict[str, set[str]]]:
        out = []
        for n in narratives:
            t = n.lower()
            pred = {}
            for axis in AXES:
                hits = self._hits(t, axis)
                if axis in SINGLE_LABEL_AXES:
                    rank = {lab: i for i, lab in enumerate(self.order[axis])}
                    best = sorted(hits, key=lambda lab: (-hits[lab], rank.get(lab, 999)))[:1]
                    pred[axis] = set(best) or {self.order[axis][0]}
                else:
                    pred[axis] = set(hits)
                    if not pred[axis] and axis in NONEMPTY_AXES:
                        pred[axis] = {self.order[axis][0]}
            out.append(pred)
        return out


class TfidfBaseline:
    name = "tfidf_logreg"

    def __init__(self, max_features: int = 100_000, C: float = 4.0, seed: int = 42):
        self.max_features, self.C, self.seed = max_features, C, seed

    def fit(self, narratives: list[str], gold_train: list[dict[str, set[str]]], val_narratives: list[str],
            gold_val: list[dict[str, set[str]]], label_lists: dict[str, list[str]]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import MultiLabelBinarizer

        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=self.max_features,
                                   sublinear_tf=True, lowercase=True)
        X = self.vec.fit_transform(narratives)
        Xv = self.vec.transform(val_narratives)
        self.models, self.mlb, self.threshold = {}, {}, {}
        for axis in AXES:
            mlb = MultiLabelBinarizer(classes=label_lists[axis])
            Y = mlb.fit_transform([g[axis] for g in gold_train])
            keep = Y.sum(0) > 0                       # a label never seen in train cannot be learned
            self.models[axis] = [self._fit_one(X, Y[:, j]) for j in np.flatnonzero(keep)]
            self.mlb[axis] = np.array(label_lists[axis])[keep]
            self.threshold[axis] = self._tune(axis, self._proba(axis, Xv), [g[axis] for g in gold_val])
        return self

    def _fit_one(self, X, y):
        """One binary logistic regression per label (a label present in every train report is
        a constant, so it gets probability 1)."""
        from sklearn.linear_model import LogisticRegression
        if y.min() == y.max():
            return float(y[0])
        return LogisticRegression(C=self.C, max_iter=2000, solver="liblinear", random_state=self.seed).fit(X, y)

    def _proba(self, axis: str, X) -> np.ndarray:
        cols = [np.full(X.shape[0], m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
                for m in self.models[axis]]
        return np.column_stack(cols)

    def _decode(self, axis: str, proba: np.ndarray, thr: float) -> list[set[str]]:
        labels = self.mlb[axis]
        out = []
        for row in proba:
            if axis in SINGLE_LABEL_AXES:
                out.append({labels[int(row.argmax())]})
                continue
            s = {labels[j] for j in np.flatnonzero(row >= thr)}
            if not s and axis in NONEMPTY_AXES:
                s = {labels[int(row.argmax())]}
            out.append(s)
        return out

    def _tune(self, axis: str, proba: np.ndarray, gold: list[set[str]]) -> float:
        from ..eval import metrics
        if axis in SINGLE_LABEL_AXES:
            return float("nan")
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
        f1s = [metrics.multilabel_prf(gold, self._decode(axis, proba, t))["micro"]["f1"] for t in grid]
        return float(grid[int(np.argmax(f1s))])

    def predict(self, narratives: list[str]) -> list[dict[str, set[str]]]:
        X = self.vec.transform(narratives)
        per_axis = {ax: self._decode(ax, self._proba(ax, X), self.threshold[ax]) for ax in AXES}
        return [{ax: per_axis[ax][i] for ax in AXES} for i in range(len(narratives))]

    def score(self, narratives: list[str]) -> dict[str, tuple[list[str], np.ndarray, np.ndarray]]:
        """Per axis: (labels, probability matrix n x L, predicted 0/1 matrix n x L).

        The 0/1 matrix is exactly what predict() returns, so labels and probabilities stay consistent.
        Labels never seen in this model's train data are absent (their probability is 0 by definition).
        """
        X = self.vec.transform(narratives)
        out = {}
        for ax in AXES:
            proba = self._proba(ax, X)
            labels = [str(x) for x in self.mlb[ax]]
            col = {lab: j for j, lab in enumerate(labels)}
            pred = np.zeros(proba.shape, dtype=bool)
            for i, s in enumerate(self._decode(ax, proba, self.threshold[ax])):
                for lab in s:
                    pred[i, col[lab]] = True
            out[ax] = (labels, proba, pred)
        return out
