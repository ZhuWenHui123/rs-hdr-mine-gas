"""RS-HDR: rule-statistics hybrid dynamic routing (reference implementation).

The router fuses two channels:

  rule channel      pi_r(e_i|u) = n_i / sum_j n_j          (0 if no match)
  semantic channel  pi_s(e_i|u) = softmax(w_i . v + b_i)   (TF-IDF + linear clf)

  fused score       J(e_i)      = pi_s + beta * h * (pi_r - pi_s)
  decision          e*          = argmax_i J(e_i) if J > eta else fallback

`h` is 1 when the rule channel matched at least one keyword, else 0.
No LLM call is made at routing time, so token consumption is zero.
"""

from __future__ import annotations

import pathlib
from typing import Dict, List

import numpy as np

from src.rules import AGENTS, FALLBACK_AGENT, RULES


class RuleScorer:
    """Keyword-hit prior. Scores are normalised over the three agents."""

    def __init__(self, rules: Dict[str, List[str]] = RULES):
        self.rules = {a: [k.lower() for k in kws] for a, kws in rules.items()}

    def hits(self, query: str) -> Dict[str, int]:
        q = query.lower()
        return {a: sum(q.count(k) for k in kws) for a, kws in self.rules.items()}

    def score(self, query: str) -> Dict[str, float]:
        h = self.hits(query)
        total = sum(h.values())
        if total == 0:
            return {a: 0.0 for a in h}
        return {a: n / total for a, n in h.items()}

    def activated(self, query: str) -> bool:
        return sum(self.hits(query).values()) > 0


class MLScorer:
    """TF-IDF + L2-regularised SGD logistic classifier."""

    def __init__(self, model_dir: pathlib.Path):
        import joblib

        self.model_dir = pathlib.Path(model_dir)
        clf_path = self.model_dir / "clf.joblib"
        tfidf_path = self.model_dir / "tfidf.joblib"
        if not (clf_path.exists() and tfidf_path.exists()):
            raise FileNotFoundError(
                f"model artifacts not found in {self.model_dir}; run src/train_router.py first"
            )
        self.clf = joblib.load(clf_path)
        self.tfidf = joblib.load(tfidf_path)

    def score(self, query: str) -> Dict[str, float]:
        x = self.tfidf.transform([query])
        probs = self.clf.predict_proba(x)[0]
        out = {a: 0.0 for a in AGENTS}
        out.update({str(c): float(p) for c, p in zip(self.clf.classes_, probs)})
        return out


class HybridRouter:
    """Fused decision rule with a confidence gate."""

    def __init__(self, rule_weight: float = 0.167, threshold: float = 0.45,
                 model_dir: str = "artifacts/router_weights", verbose: bool = False,
                 channel: str = "fused"):
        self.rule_scorer = RuleScorer()
        self.ml_scorer = MLScorer(pathlib.Path(model_dir))
        self.rule_weight = float(rule_weight)
        self.threshold = float(threshold)
        self.verbose = verbose
        self.channel = channel

    def decide(self, query: str) -> str:
        r = self.rule_scorer.score(query)
        m = self.ml_scorer.score(query)
        activated = self.rule_scorer.activated(query)

        if self.channel == "rule":
            # pure rule configuration: unmatched queries cannot be dispatched
            if not activated:
                return FALLBACK_AGENT
            best = max(r, key=r.get)
            return best if r[best] > self.threshold else FALLBACK_AGENT

        beta = self.rule_weight
        fused = {}
        for a in AGENTS:
            if self.channel == "semantic":
                fused[a] = m[a]
            elif activated:
                fused[a] = m[a] + beta * (r[a] - m[a])
            else:
                fused[a] = m[a]

        best = max(fused, key=fused.get)
        if self.verbose:
            print(f"[route] rule_hit={activated} best={best} score={fused[best]:.4f}")
        return best if fused[best] > self.threshold else FALLBACK_AGENT


def fuse_vectorized(m: np.ndarray, r: np.ndarray, activated: np.ndarray,
                    beta: float) -> np.ndarray:
    """Vectorised fusion used by the grid search.

    m, r: (n_samples, n_agents) probabilities. activated: (n_samples,) bool.
    Returns (n_samples, n_agents) fused scores.
    """
    fused = m + beta * np.expand_dims(activated.astype(float), 1) * (r - m)
    return fused


def predict_from_fused(fused: np.ndarray, eta: float) -> np.ndarray:
    """argmax with a confidence gate; low-confidence samples go to fallback."""
    best = fused.argmax(axis=1)
    top = fused.max(axis=1)
    out = best.copy()
    out[top <= eta] = -1
    return out
