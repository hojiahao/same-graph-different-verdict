"""Budget allocation for sampling without replacement with a per-queue retention target."""
from fractions import Fraction
from math import comb
from random import Random


def fraction(value):
    return Fraction(str(value))


def relative_requirement(absolute_goal, baseline_lower):
    """Translate an externally justified initial-recall lower bound into retention."""
    goal = fraction(absolute_goal)
    if not 0 < goal <= 1:
        raise ValueError("The absolute recall goal must lie in (0,1]")
    if baseline_lower is None or not goal <= fraction(baseline_lower) <= 1:
        raise ValueError("A positive baseline recall lower bound at least as high as the goal is required")
    return goal / fraction(baseline_lower)


def tail(pool, draws, successes, allowed):
    """Exact probability of more than allowed successes in a sample of size draws."""
    upper = min(draws, successes)
    lower = max(allowed + 1, draws + successes - pool)
    ways = sum(comb(successes,j) * comb(pool-successes,draws-j) for j in range(lower,upper+1))
    return Fraction(ways,comb(pool,draws))


def risk_bound(pool, draws, retention, stop_at=None):
    """Worst case for any fixed configuration of true and false alerts in the pool."""
    retention = fraction(retention)
    if not (0 < retention <= 1 and 0 <= draws <= pool):
        raise ValueError("Invalid retention or sample size")
    loss = 1 - retention
    if loss == 0:
        return Fraction(int(draws != 0))
    worst = Fraction(0)
    # For each allowed loss j, the tail increases up to the last t with floor(loss*t)==j.
    for j in range(draws):
        t = min(pool, ((j+1)*loss.denominator-1)//loss.numerator)
        if loss*t >= j and t:
            worst = max(worst,tail(pool,draws,t,j))
            if stop_at is not None and worst > stop_at:
                return worst
        if t == pool:
            break
    return worst


def choose_reviews(margins, rng, retention='0.90', risk='0.05', budget='0.05'):
    """Return positions within the initial-alert array, eligible shortlist and exact risk bound."""
    budget, risk, retention = map(fraction,(budget,risk,retention))
    if not (0<=budget<=1 and 0<=risk<1 and 0<retention<=1):
        raise ValueError("Invalid budget, risk or retention")
    ordered = list(range(len(margins)))
    rng.shuffle(ordered)
    ordered.sort(key=margins.__getitem__)
    pool = ordered[:len(ordered)//2]
    left, right = 0, min(len(pool), int(budget*len(ordered)))
    while left < right:
        middle = (left+right+1)//2
        if risk_bound(len(pool),middle,retention,risk) <= risk:
            left = middle
        else:
            right = middle-1
    return rng.sample(pool,left), pool, risk_bound(len(pool),left,retention)
