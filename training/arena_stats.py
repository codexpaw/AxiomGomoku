"""Sequential likelihood ratio on the five possible paired-game scores."""
import math

_SCORES = (0.0, 0.25, 0.5, 0.75, 1.0)


def paired_sprt(counts, elo0=0.0, elo1=50.0, alpha=0.05, beta=0.05):
    total = sum(counts)
    if len(counts) != 5 or any(n < 0 for n in counts) or total == 0:
        return {"llr": 0.0, "decision": "inconclusive", "pairs": total}
    # Empirical likelihood under a constrained mean. A small symmetric
    # pseudocount handles zero cells and permits an interior solution.
    weights = [n + 0.25 for n in counts]
    weight_sum = sum(weights)

    def log_likelihood(elo):
        mean = 1.0 / (1.0 + 10.0 ** (-elo / 400.0))
        delta = [s - mean for s in _SCORES]
        lo, hi = -1.0 / (1.0 - mean), 1.0 / mean
        for _ in range(55):
            mid = (lo + hi) * 0.5
            derivative = sum(w * d / (1.0 + mid * d) for w, d in zip(weights, delta))
            if derivative > 0:
                lo = mid
            else:
                hi = mid
        multiplier = (lo + hi) * 0.5
        return -total / weight_sum * sum(w * math.log1p(multiplier * d) for w, d in zip(weights, delta))

    llr = log_likelihood(elo1) - log_likelihood(elo0)
    decision = "inconclusive"
    if llr >= math.log((1 - beta) / alpha):
        decision = "accept_h1"
    elif llr <= math.log(beta / (1 - alpha)):
        decision = "accept_h0"
    return {"llr": llr, "decision": decision, "pairs": total}


def paired_randomization(counts, alpha=0.05):
    """Exact fixed-sample test under exchangeability within each opening pair."""
    pairs = sum(counts)
    observed = sum((score - 2) * count for score, count in enumerate(counts))
    # The centered paired scores have magnitudes 0, 1 or 2. Under the null,
    # swapping the candidate and incumbent independently flips each sign.
    distribution = {0: 1}
    for magnitude, count in ((1, counts[1] + counts[3]), (2, counts[0] + counts[4])):
        for _ in range(count):
            next_distribution = {}
            for score, multiplicity in distribution.items():
                for signed in (score - magnitude, score + magnitude):
                    next_distribution[signed] = next_distribution.get(signed, 0) + multiplicity
            distribution = next_distribution
    assignments = sum(distribution.values())
    p_win = sum(n for score, n in distribution.items() if score >= observed) / assignments
    p_loss = sum(n for score, n in distribution.items() if score <= observed) / assignments
    decision = "inconclusive"
    if observed > 0 and p_win <= alpha:
        decision = "accept_h1"
    elif observed < 0 and p_loss <= alpha:
        decision = "accept_h0"
    return {"p_win": p_win, "p_loss": p_loss, "decision": decision, "pairs": pairs}
