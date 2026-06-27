"""Stage 3 - per-day route optimization (a small Traveling Salesman Problem)."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from .models import Attraction

EARTH_RADIUS_KM = 6371.0088


def haversine_km(a: Attraction, b: Attraction) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def route_distance(order: Sequence[Attraction]) -> float:
    return sum(haversine_km(order[i], order[i + 1]) for i in range(len(order) - 1))


def nearest_neighbor(stops: Sequence[Attraction], start: int = 0) -> List[Attraction]:
    if len(stops) <= 2:
        return list(stops)
    unvisited = list(stops)
    tour = [unvisited.pop(start)]
    while unvisited:
        last = tour[-1]
        nxt = min(range(len(unvisited)), key=lambda i: haversine_km(last, unvisited[i]))
        tour.append(unvisited.pop(nxt))
    return tour


def two_opt(order: List[Attraction], max_passes: int = 50) -> List[Attraction]:
    best = list(order)
    n = len(best)
    if n < 4:
        return best
    improved = True
    passes = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                a, b = best[i], best[i + 1]
                c = best[j]
                d = best[j + 1] if j + 1 < n else None
                before = haversine_km(a, b) + (haversine_km(c, d) if d else 0.0)
                after = haversine_km(a, c) + (haversine_km(b, d) if d else 0.0)
                if after + 1e-9 < before:
                    best[i + 1:j + 1] = reversed(best[i + 1:j + 1])
                    improved = True
    return best


def optimize_day(stops: Sequence[Attraction]) -> Tuple[List[Attraction], float, float]:
    """Return (optimized_order, distance_before, distance_after).

    distance_before is the stops in selection order (unoptimized route);
    distance_after is after nearest-neighbor + 2-opt on the same set.
    """
    if len(stops) <= 1:
        return list(stops), 0.0, 0.0
    before = route_distance(stops)
    nn = nearest_neighbor(stops)
    opt = two_opt(nn)
    after = route_distance(opt)
    if after > before:
        return list(stops), before, before
    return opt, before, after
