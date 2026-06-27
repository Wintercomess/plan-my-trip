"""Core data model: the dataclasses that flow through the pipeline.

The parser produces a Constraints; the solver and optimizer produce an Itinerary
made of DayPlans; the evaluator scores that Itinerary.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

VALID_CATEGORIES = ["history", "art", "nature", "food", "shopping", "landmark"]


@dataclass
class Attraction:
    id: str
    name: str
    city: str
    lat: float
    lon: float
    duration_hours: float
    price_usd: float
    category: str
    description: str = ""

    @staticmethod
    def from_dict(d: dict) -> "Attraction":
        return Attraction(
            id=d["id"], name=d["name"], city=d["city"],
            lat=float(d["lat"]), lon=float(d["lon"]),
            duration_hours=float(d["duration_hours"]),
            price_usd=float(d["price_usd"]),
            category=d["category"], description=d.get("description", ""),
        )


@dataclass
class Constraints:
    """Structured form of the user's request (output of stage 1)."""
    city: str
    days: int
    budget_usd: float
    interests: List[str]
    hours_per_day: float

    def normalized(self) -> "Constraints":
        interests = [c.lower().strip() for c in self.interests if c.lower().strip() in VALID_CATEGORIES]
        if not interests:
            interests = list(VALID_CATEGORIES)   # no preference -> consider everything
        return Constraints(
            city=self.city.strip(),
            days=max(1, int(self.days)),
            budget_usd=max(0.0, float(self.budget_usd)),
            interests=interests,
            hours_per_day=max(1.0, float(self.hours_per_day)),
        )

    def to_dict(self) -> dict:
        return {
            "city": self.city, "days": self.days, "budget_usd": self.budget_usd,
            "interests": self.interests, "hours_per_day": self.hours_per_day,
        }


@dataclass
class DayPlan:
    day_index: int                                            # 1-based
    stops: List[Attraction] = field(default_factory=list)     # in visit order
    travel_km: float = 0.0

    @property
    def visit_hours(self) -> float:
        return sum(a.duration_hours for a in self.stops)

    @property
    def cost_usd(self) -> float:
        return sum(a.price_usd for a in self.stops)


@dataclass
class Itinerary:
    constraints: Constraints
    days: List[DayPlan] = field(default_factory=list)
    skipped: List[Attraction] = field(default_factory=list)
    narrative: str = ""

    @property
    def total_cost(self) -> float:
        return sum(d.cost_usd for d in self.days)

    @property
    def total_travel_km(self) -> float:
        return sum(d.travel_km for d in self.days)

    @property
    def num_attractions(self) -> int:
        return sum(len(d.stops) for d in self.days)


def load_attractions(path: Optional[str] = None) -> List[Attraction]:
    """Load the bundled attraction dataset."""
    if path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "data", "attractions.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Attraction.from_dict(d) for d in raw["attractions"]]


def list_cities(attractions: List[Attraction]) -> List[str]:
    seen = []
    for a in attractions:
        if a.city not in seen:
            seen.append(a.city)
    return seen
