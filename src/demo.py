"""Run the full pipeline on a sample request and print the itinerary.

    python -m src.demo
    python -m src.demo "2 days in Rome, $150 budget, love history and food, 7 hours a day"
"""
from __future__ import annotations

import sys

from .itinerary import plan_trip
from .llm_client import LLMClient
from .models import list_cities, load_attractions


def main(argv):
    request = argv[1] if len(argv) > 1 else (
        "I want a 3-day trip to Tokyo, budget around $200, "
        "I love history and food, about 8 hours per day."
    )
    attractions = load_attractions()
    cities = list_cities(attractions)
    client = LLMClient()

    print(f"Request: {request}\n")
    print(f"LLM available: {client.available} "
          f"(model={client.model if client.available else 'n/a'})\n")

    itin, source, per_day = plan_trip(request, attractions, cities, client)
    print(f"Parsed constraints ({source}): {itin.constraints.to_dict()}\n")
    print(itin.narrative)


if __name__ == "__main__":
    main(sys.argv)
