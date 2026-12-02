"""Model specifications: which columns enter Models A, B, C and C_alone.

  A       = controls (earnings surprise, firm controls) + release metrics (``controls.release_metrics``)
  B       = A + dictionary measures (method 1: NLTK tokens + Loughran-McDonald lists)
            + release x call interactions (``models.measures.interactions``, built on dictionary tone)
  C       = B + FinBERT sentence-level sentiment (method 2)
  C_alone = A + FinBERT + FinBERT-tone interactions (``models.measures.finbert_interactions``)

A, B and C nest, so B - A is the value of dictionary language (with its interactions) and C - B
the value FinBERT adds on top; dictionary interactions are in both B and C, so they never enter
C - B. C_alone vs. B compares each tone method with its own interactions. C_alone vs. B compares the two methods head to head; they are not nested, so
that comparison uses Delta IC / Delta R^2 with bootstrap p-values, not Clark-West.
``COMPARISONS`` lists every (base, alternative, nested) pair that is reported.

Every model runs in two legs that differ only in the reaction control added to Model A's
controls (``controls.reaction_legs``): the main leg uses CAR[-1,+1] (``car_m1_1``), the
comparison leg CAR[0,+1] (``car_0_1``). ``model_specs_by_leg`` returns both. Measures from methods 3-4 (embeddings, LLM rating) are
listed under ``models.measures.later`` and stay out of A/B/C for now.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    target: str
    regressors: tuple[str, ...]
    fixed_effects: tuple[str, ...] = ()


COMPARISONS = (("A", "B", True), ("A", "C", True), ("A", "C_alone", True),
               ("B", "C", True), ("B", "C_alone", False))


def comparisons(models) -> list[tuple[str, str, bool]]:
    """``COMPARISONS`` for the models present, with C / C_alone once per FinBERT leg
    (``C@<checkpoint>``), plus each pair of legs head to head (same model, other checkpoint:
    not nested)."""
    have = set(models)
    legs = sorted({m.split("@", 1)[1] for m in have if "@" in m})
    out = [("A", "B", True)]
    for suf in ([""] if {"C", "C_alone"} & have else []) + [f"@{v}" for v in legs]:
        out += [(b, a + suf, n) for b, a, n in COMPARISONS if a in ("C", "C_alone")]
    for i, x in enumerate(legs):
        for y in legs[i + 1:]:
            out += [(f"C@{x}", f"C@{y}", False), (f"C_alone@{x}", f"C_alone@{y}", False)]
    return [c for c in out if c[0] in have and c[1] in have]


def model_specs(cfg: dict, target: str = "car_2_20",
                reaction: str | None = None) -> dict[str, ModelSpec]:
    """Models A / B / C / C_alone for one leg; ``reaction`` defaults to the main leg."""
    reaction = reaction or cfg["controls"]["reaction_legs"]["main"]
    c = cfg["controls"]
    controls = tuple(c["include"]) + tuple(c.get("release_metrics", ())) + (reaction,)
    m = cfg["models"]["measures"]
    dictionary = tuple(m["dictionary"]) + tuple(m.get("interactions", ()))
    finbert = tuple(m["finbert"])
    fe = tuple(cfg["models"]["fixed_effects"])
    return {
        "A": ModelSpec("A", target, controls, fe),
        "B": ModelSpec("B", target, controls + dictionary, fe),
        "C": ModelSpec("C", target, controls + dictionary + finbert, fe),
        "C_alone": ModelSpec("C_alone", target,
                             controls + finbert + tuple(m.get("finbert_interactions", ())), fe),
    }


def model_specs_by_leg(cfg: dict, target: str = "car_2_20") -> dict[str, dict[str, ModelSpec]]:
    """{leg name: models}, e.g. {"main": {...}, "comparison": {...}}."""
    return {leg: model_specs(cfg, target, reaction)
            for leg, reaction in cfg["controls"]["reaction_legs"].items()}
