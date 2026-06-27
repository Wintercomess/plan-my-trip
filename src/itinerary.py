"""Glue: run the full pipeline and render the final itinerary text (stage 4).

plan_itinerary() runs selection (stage 2) + route optimization (stage 3) and
records, per day, the travel distance before and after 2-opt. render_narrative()
turns the structured plan into readable text via the LLM, with a deterministic
template as fallback.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from .llm_client import LLMClient
from .models import Attraction, Constraints, Itinerary
from .parser import parse_request
from .route import optimize_day
from .solver import solve


def plan_itinerary(
    attractions: List[Attraction], c: Constraints
) -> Tuple[Itinerary, List[Tuple[float, float]]]:
    """Select attractions then optimize each day's route.

    Returns (itinerary, per_day_distance) where per_day_distance[i] is
    (distance_before_2opt, distance_after_2opt) for day i.
    """
    itin = solve(attractions, c)
    per_day = []
    for day in itin.days:
        ordered, before, after = optimize_day(day.stops)
        day.stops = ordered
        day.travel_km = after
        per_day.append((before, after))
    return itin, per_day


def render_narrative(itin: Itinerary, client: Optional[LLMClient] = None) -> str:
    """Human-readable itinerary. LLM first, template fallback."""
    if client is not None and client.available:
        text = _render_with_llm(itin, client)
        if text:
            return text
    return render_template(itin)


def _render_with_llm(itin: Itinerary, client: LLMClient) -> Optional[str]:
    facts = _structured_summary(itin)
    system = (
        "You are a friendly travel assistant. Write a clear, concise day-by-day "
        "itinerary from the structured plan provided. Keep every attraction, its "
        "order, and the day it belongs to exactly as given - do NOT add, drop, or "
        "reorder attractions, and do not invent prices. If a day is marked as a "
        "free day, present it as a free/rest day and do not invent attractions for "
        "it. Use short paragraphs or simple lists. End with the total estimated cost."
    )
    text = client.chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": facts},
        ],
        temperature=0.4,
        max_tokens=1200,
    )
    return text.strip() if text else None


def render_template(itin: Itinerary) -> str:
    c = itin.constraints
    lines = [
        f"# {c.days}-Day Trip to {c.city}",
        "",
        f"Budget: ${c.budget_usd:.0f}  ·  Up to {c.hours_per_day:.0f}h/day  ·  "
        f"Interests: {', '.join(c.interests)}",
        "",
    ]
    for day in itin.days:
        lines.append(f"## Day {day.day_index}")
        if not day.stops:
            lines.append("_Free day — the city's highlights fit the earlier days, "
                         "so this day is open to relax, revisit a favorite, or take a day trip._")
            lines.append("")
            continue
        for k, a in enumerate(day.stops, 1):
            price = "free" if a.price_usd == 0 else f"${a.price_usd:.0f}"
            lines.append(
                f"{k}. **{a.name}** ({a.category}) - {a.duration_hours:g}h, {price}. "
                f"{a.description}"
            )
        lines.append(
            f"_Day total: {day.visit_hours:g}h visiting, ${day.cost_usd:.0f}, "
            f"{day.travel_km:.1f} km travel._"
        )
        lines.append("")
    lines.append(
        f"**Trip total: ${itin.total_cost:.0f} of ${c.budget_usd:.0f} budget, "
        f"{itin.num_attractions} attractions, {itin.total_travel_km:.1f} km total travel.**"
    )
    if itin.skipped:
        lines.append("")
        lines.append(
            "_Left out to respect the budget/time limits: "
            + ", ".join(a.name for a in itin.skipped[:8])
            + ("..." if len(itin.skipped) > 8 else "")
            + "._"
        )
    return "\n".join(lines)


def _structured_summary(itin: Itinerary) -> str:
    c = itin.constraints
    out = [
        f"City: {c.city}",
        f"Days: {c.days}, budget: ${c.budget_usd:.0f}, hours/day: {c.hours_per_day:g}, "
        f"interests: {', '.join(c.interests)}",
        "",
    ]
    for day in itin.days:
        if not day.stops:
            out.append(f"Day {day.day_index}: (free day - nothing scheduled)")
            continue
        out.append(f"Day {day.day_index} (visit order):")
        for k, a in enumerate(day.stops, 1):
            price = "free" if a.price_usd == 0 else f"${a.price_usd:.0f}"
            out.append(f"  {k}. {a.name} - {a.category}, {a.duration_hours:g}h, {price}")
        out.append(f"  day cost ${day.cost_usd:.0f}, travel {day.travel_km:.1f} km")
    out.append(f"Total cost: ${itin.total_cost:.0f}")
    return "\n".join(out)


def plan_trip(
    text: str,
    attractions: List[Attraction],
    cities: List[str],
    client: Optional[LLMClient] = None,
):
    """End-to-end convenience: parse -> plan -> render.

    Returns (itinerary, parse_source, per_day_distances).
    """
    constraints, source = parse_request(text, cities, client)
    itin, per_day = plan_itinerary(attractions, constraints)
    itin.narrative = render_narrative(itin, client)
    return itin, source, per_day
