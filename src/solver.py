"""Stage 2 - attraction selection as a greedy constraint-satisfaction step.

Rank attractions by how well they match the traveler's interests, then pack them
into days. We fill each day up toward the hours_per_day limit before moving on to
the next day, so a used day is a full day rather than a half-empty one; if the
city runs out of attractions, the remaining days are simply left free. Before
adding an attraction we check two hard constraints: the day's hours stay within
hours_per_day, and total spend stays within budget_usd. Anything that fits no day
is skipped (constraints are never violated). Interests are a priority list, so a
match on the first-listed interest outranks a match on a later one.
"""
from __future__ import annotations

from typing import List

from .models import Attraction, Constraints, DayPlan, Itinerary


def relevance(a: Attraction, interests: List[str]) -> float:
    """Higher = better match; respects the order interests are listed in."""
    if a.category in interests:
        return float(len(interests) - interests.index(a.category))
    return 0.0


def rank_candidates(attractions: List[Attraction], c: Constraints) -> List[Attraction]:
    # relevance desc, then cheaper, then shorter (to fit more under the limits)
    return sorted(
        attractions,
        key=lambda a: (-relevance(a, c.interests), a.price_usd, a.duration_hours),
    )


def solve(attractions: List[Attraction], c: Constraints) -> Itinerary:
    c = c.normalized()
    pool = [a for a in attractions if a.city == c.city]
    ranked = rank_candidates(pool, c)

    days = [DayPlan(day_index=i + 1) for i in range(c.days)]
    spent = 0.0
    skipped: List[Attraction] = []

    for a in ranked:
        if spent + a.price_usd > c.budget_usd + 1e-9:          # budget (trip-wide)
            skipped.append(a)
            continue
        # first-fit: drop it into the earliest day that still has time, so the
        # early days fill up and later days stay free if attractions run out
        placed = False
        for d in days:
            if d.visit_hours + a.duration_hours <= c.hours_per_day + 1e-9:
                d.stops.append(a)
                spent += a.price_usd
                placed = True
                break
        if not placed:
            skipped.append(a)

    return Itinerary(constraints=c, days=days, skipped=skipped)
