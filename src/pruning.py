"""Top-K stakeholder pruning of harm-benefit trees."""
import math

EXTENT = {"minor": 0.25, "significant": 0.50, "substantial": 0.75, "major": 1.00}
LIKELIHOOD = {"low": 0.33, "medium": 0.66, "high": 1.00}
DOWNSTREAM_DISCOUNT = 0.8
BENEFIT_WEIGHT = 0.5


def _normalize(value):
    return value.strip().lower() if isinstance(value, str) else ""


def _impact(actions):
    return sum(
        EXTENT.get(_normalize(effect.get("extent")), 0.0)
        * LIKELIHOOD.get(_normalize(effect.get("likelihood")), 0.0)
        * (DOWNSTREAM_DISCOUNT if effect.get("immediacy") is False else 1.0)
        for action in actions or []
        for effect in action.get("effects") or []
    )


def stakeholder_score(stakeholder):
    """Harms minus discounted benefits for one stakeholder, with fixed coefficients."""
    return _impact(stakeholder.get("harms")) - BENEFIT_WEIGHT * _impact(stakeholder.get("benefits"))


def keep_top_k(tree, k):
    """Keep the k highest-scoring stakeholders, in their original order."""
    if not isinstance(tree, list) or len(tree) <= k:
        return tree
    scores = [stakeholder_score(s) if isinstance(s, dict) else -math.inf for s in tree]
    ranked = sorted(range(len(tree)), key=lambda i: (-scores[i], i))
    return [tree[i] for i in sorted(ranked[:k])]
