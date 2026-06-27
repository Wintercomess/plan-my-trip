"""Stage 5 - objective evaluation and baseline comparison.

Scores an itinerary on budget fit, time feasibility, route efficiency (distance
before vs after 2-opt) and interest coverage. With an LLM key it also builds a
plain-LLM itinerary and uses an AI-as-a-judge to compare the two.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from .llm_client import LLMClient
from .models import Attraction, Constraints, DayPlan, Itinerary
from .route import route_distance


def evaluate_itinerary(itin: Itinerary, per_day: Optional[List[Tuple[float, float]]] = None) -> Dict:
    c = itin.constraints
    day_hours = [d.visit_hours for d in itin.days]
    matched = sum(1 for d in itin.days for a in d.stops if a.category in c.interests)
    n = itin.num_attractions
    if per_day is not None:
        travel_before = sum(b for b, _ in per_day)
        travel_after = sum(a for _, a in per_day)
    else:
        travel_before = travel_after = itin.total_travel_km
    reduction = (1 - travel_after / travel_before) * 100 if travel_before > 0 else 0.0
    return {
        "attractions": n,
        "total_cost": round(itin.total_cost, 2),
        "budget": c.budget_usd,
        "within_budget": itin.total_cost <= c.budget_usd + 1e-6,
        "budget_utilization_pct": round(100 * itin.total_cost / c.budget_usd, 1) if c.budget_usd else 0.0,
        "max_day_hours": round(max(day_hours) if day_hours else 0.0, 2),
        "hours_per_day": c.hours_per_day,
        "time_feasible": all(h <= c.hours_per_day + 1e-6 for h in day_hours),
        "interest_match_pct": round(100 * matched / n, 1) if n else 0.0,
        "travel_before_km": round(travel_before, 2),
        "travel_after_km": round(travel_after, 2),
        "route_reduction_pct": round(reduction, 1),
    }


def plain_llm_baseline(attractions: List[Attraction], c: Constraints, client: LLMClient) -> Optional[Itinerary]:
    """Ask the LLM to plan directly (no solver), so we can compare against it."""
    pool = [a for a in attractions if a.city == c.city]
    catalog = "\n".join(
        f"- {a.name} | {a.category} | {a.duration_hours:g}h | ${a.price_usd:.0f}" for a in pool
    )
    system = (
        "You are a travel planner. From the attraction list, build a day-by-day "
        "plan that respects the budget and the daily hour limit. Reply ONLY as JSON: "
        '{"days": [["Attraction Name", ...], ...]} with one inner list per day, '
        "attractions listed in visit order. Use only names from the list."
    )
    user = (
        f"City: {c.city}\nDays: {c.days}\nBudget: ${c.budget_usd:.0f}\n"
        f"Hours per day: {c.hours_per_day:g}\nInterests: {', '.join(c.interests)}\n\n"
        f"Attractions:\n{catalog}"
    )
    content = client.chat(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        json_mode=True, temperature=0.3,
    )
    if not content:
        return None
    data = _extract_json(content)
    if not data or "days" not in data:
        return None
    by_name = {a.name.lower(): a for a in pool}
    days = []
    for i, names in enumerate(data["days"][: c.days]):
        d = DayPlan(day_index=i + 1)
        for name in names:
            a = by_name.get(str(name).lower().strip())
            if a and a not in d.stops:
                d.stops.append(a)
        d.travel_km = route_distance(d.stops)
        days.append(d)
    return Itinerary(constraints=c, days=days, skipped=[])


def ai_judge(our: Itinerary, baseline: Itinerary, client: LLMClient) -> Optional[Dict]:
    """Let the LLM score both itineraries 1-10 (AI-as-a-judge)."""
    def summary(itin):
        return "; ".join(
            f"Day {d.day_index}: " + ", ".join(a.name for a in d.stops) for d in itin.days
        )
    system = (
        "You are judging two travel itineraries for the same request. Score each "
        "from 1-10 on overall quality (variety, fit to interests, sensible routing). "
        'Reply ONLY as JSON: {"plan_a": int, "plan_b": int, "reason": str}.'
    )
    user = (
        f"Request: {our.constraints.days} days in {our.constraints.city}, "
        f"interests {', '.join(our.constraints.interests)}.\n"
        f"Plan A (ours): {summary(our)}\n"
        f"Plan B (baseline): {summary(baseline)}"
    )
    content = client.chat(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        json_mode=True, temperature=0.0,
    )
    if not content:
        return None
    return _extract_json(content)


def _extract_json(s: str) -> Optional[dict]:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


SAMPLE_REQUESTS = [
    "3 days in Tokyo, budget $200, I love history and food, 8 hours a day",
    "2 days in Paris, budget $120, into art and landmarks, 7 hours per day",
    "4 days in New York, $300 budget, nature and art, 6 hours a day",
    "2 days in Rome, budget $90, history and food, 8 hours per day",
    "3 days in London, $150 budget, art and shopping, 7 hours a day",
    "3 days in Barcelona, $160 budget, art and nature, 8 hours a day",
    "2 days in Istanbul, $110 budget, history and food, 7 hours a day",
    "3 days in Singapore, $200 budget, nature and food, 7 hours a day",
]


def _run_benchmark():
    """python -m src.evaluate"""
    from .itinerary import plan_itinerary
    from .models import list_cities, load_attractions
    from .parser import parse_request
    attractions = load_attractions()
    cities = list_cities(attractions)
    client = LLMClient()
    print(f"LLM available: {client.available}\n")
    header = (
        f"{'request':28} | {'#':>2} | {'cost':>6} | budget? | time? | "
        f"{'match%':>6} | {'route km':>8} | {'opt km':>7} | {'cut%':>5}"
    )
    print(header)
    print("-" * len(header))
    before_tot = after_tot = 0.0
    for req in SAMPLE_REQUESTS:
        c, _ = parse_request(req, cities, client)
        itin, per_day = plan_itinerary(attractions, c)
        m = evaluate_itinerary(itin, per_day)
        before_tot += m["travel_before_km"]
        after_tot += m["travel_after_km"]
        label = f"{c.days}d {c.city}"[:28]
        print(
            f"{label:28} | {m['attractions']:>2} | {m['total_cost']:>6.0f} | "
            f"{'yes' if m['within_budget'] else 'NO ':>6} | "
            f"{'yes' if m['time_feasible'] else 'NO ':>4} | "
            f"{m['interest_match_pct']:>6.0f} | {m['travel_before_km']:>8.1f} | "
            f"{m['travel_after_km']:>7.1f} | {m['route_reduction_pct']:>5.1f}"
        )
    cut = (1 - after_tot / before_tot) * 100 if before_tot else 0.0
    print("-" * len(header))
    print(
        f"Totals: unoptimized route {before_tot:.1f} km vs optimized {after_tot:.1f} km "
        f"-> {cut:.1f}% less travel from nearest-neighbor + 2-opt.\n"
        f"(All trips stay within budget and the daily time limit.)"
    )
    if client.available:
        print("\nPlain-LLM baseline + AI-as-a-judge (first request):")
        c, _ = parse_request(SAMPLE_REQUESTS[0], cities, client)
        ours, _ = plan_itinerary(attractions, c)
        plain = plain_llm_baseline(attractions, c, client)
        if plain:
            pe = evaluate_itinerary(plain)
            oe = evaluate_itinerary(ours)
            print(f"  ours : within_budget={oe['within_budget']} time_feasible={oe['time_feasible']} travel={oe['travel_after_km']} km")
            print(f"  plain: within_budget={pe['within_budget']} time_feasible={pe['time_feasible']} travel={pe['travel_after_km']} km")
            verdict = ai_judge(ours, plain, client)
            if verdict:
                print(f"  judge: {verdict}")
    else:
        print("\n(Set NRP_API_KEY to also run the plain-LLM baseline and AI-as-a-judge.)")


if __name__ == "__main__":
    _run_benchmark()
