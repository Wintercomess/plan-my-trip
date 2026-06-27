"""Stage 1 - requirement parsing: natural language -> Constraints.

Primary path: ask the LLM to emit a small JSON object. Fallback path: a
deterministic rule-based parser using regular expressions and keyword matching,
so the system still works with no LLM available.
"""
from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

from .llm_client import LLMClient
from .models import VALID_CATEGORIES, Constraints

# words a user might use mapped to our six categories
INTEREST_KEYWORDS = {
    "history": ["history", "historic", "historical", "temple", "castle", "ruins", "ancient", "heritage"],
    "art": ["art", "museum", "gallery", "painting", "exhibit", "culture", "cultural"],
    "nature": ["nature", "park", "garden", "outdoors", "green", "walk", "scenery"],
    "food": ["food", "eat", "eating", "cuisine", "restaurant", "market", "foodie", "culinary"],
    "shopping": ["shopping", "shop", "shops", "store", "stores", "mall", "boutique"],
    "landmark": ["landmark", "landmarks", "sights", "sightseeing", "views", "iconic", "famous"],
}

SYSTEM_PROMPT = (
    "You convert a traveler's request into structured trip constraints. "
    "Reply with ONLY a JSON object, no prose, with exactly these keys: "
    "city (string), days (integer), budget_usd (number), "
    "interests (array of strings, each one of: history, art, nature, food, shopping, landmark), "
    "hours_per_day (number). "
    "If a field is not stated, choose a sensible default: days=3, budget_usd=300, "
    "interests=[], hours_per_day=8. Pick the city from this list when possible: {cities}."
)


def parse_with_llm(text: str, cities: List[str], client: LLMClient) -> Optional[Constraints]:
    content = client.chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(cities=", ".join(cities))},
            {"role": "user", "content": text},
        ],
        json_mode=True,
        temperature=0.0,
    )
    if not content:
        return None
    data = _extract_json(content)
    if not data:
        return None
    try:
        return Constraints(
            city=str(data.get("city", "")),
            days=int(data.get("days", 3)),
            budget_usd=float(data.get("budget_usd", 300)),
            interests=list(data.get("interests", [])),
            hours_per_day=float(data.get("hours_per_day", 8)),
        ).normalized()
    except (TypeError, ValueError):
        return None


def parse_with_rules(text: str, cities: List[str]) -> Constraints:
    low = text.lower()

    # city: match a known city name (allow "new york"/"nyc")
    city = ""
    for c in cities:
        if c.lower() in low:
            city = c
            break
    if not city and "nyc" in low:
        city = next((c for c in cities if c.lower() == "new york"), cities[0] if cities else "New York")
    if not city:
        city = cities[0] if cities else ""

    # days
    days = 3
    m = re.search(r"(\d+)\s*[- ]?\s*day", low)
    if m:
        days = int(m.group(1))

    # budget: $1,200 or 1200 dollars or budget of 800
    budget = 300.0
    m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", low)
    if not m:
        m = re.search(r"([\d,]+(?:\.\d+)?)\s*(?:dollars|usd|budget)", low)
    if not m:
        m = re.search(r"budget(?:\s*of)?\s*\$?\s*([\d,]+(?:\.\d+)?)", low)
    if m:
        budget = float(m.group(1).replace(",", ""))

    # hours per day
    hours = 8.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*hours?\s*(?:per|a|each)?\s*day", low)
    if m:
        hours = float(m.group(1))

    # interests
    interests = []
    for cat, words in INTEREST_KEYWORDS.items():
        if any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in words):
            interests.append(cat)

    return Constraints(city=city, days=days, budget_usd=budget,
                       interests=interests, hours_per_day=hours).normalized()


def parse_request(
    text: str,
    cities: List[str],
    client: Optional[LLMClient] = None,
) -> Tuple[Constraints, str]:
    """Parse `text` into Constraints. Returns (constraints, source) where source
    is 'llm' or 'rules' so the UI can show which path was used."""
    if client is not None and client.available:
        parsed = parse_with_llm(text, cities, client)
        if parsed is not None and parsed.city:
            # if the LLM didn't return a known city, snap to rules for the city
            if parsed.city not in cities:
                rule_city = parse_with_rules(text, cities).city
                parsed.city = rule_city or parsed.city
            return parsed, "llm"
    return parse_with_rules(text, cities), "rules"


def _extract_json(s: str) -> Optional[dict]:
    s = s.strip()
    # strip ```json fences if present
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None
