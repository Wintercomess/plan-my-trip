# PlanMyTrip — An LLM-Powered Constraint-Based Travel Planner

CPSC 481 Final Project · William Wang (individual)

PlanMyTrip turns a short request (city, days, budget, interests, hours per day)
into a full day-by-day itinerary that stays within budget and the daily time
limit, with each day's visit order optimized to cut travel distance.

## Quick start

**Windows:** double-click **`run.bat`** — it installs the requirements and opens
the app in your browser.

**Any system (two commands):**

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Fill in the trip on the left, click
**Plan my trip**, and the itinerary and route map appear on the right.

> **Optional — enable the LLM** (NRP Managed LLMs, free for CSUF students):
> copy `.env.example` to `.env` and paste in your key. The app loads `.env`
> automatically. Without a key it still runs end-to-end using a rule-based
> parser and template renderer. Do **not** submit your real `.env`.

## How it works

The LLM is **one stage of the pipeline, not the whole solution** — the planning
is done by classic AI methods:

```
[1] Requirement parsing   LLM -> structured JSON constraints        (rule-based fallback)
[2] Attraction selection  greedy constraint satisfaction: rank by interest,
                          assign to days, check budget + daily-time limits
[3] Route optimization    per-day TSP: nearest-neighbor + 2-opt (haversine distance)
[4] Itinerary rendering   LLM -> readable itinerary                 (template fallback)
[5] Evaluation            budget fit, time feasibility, distance before/after 2-opt,
                          and a plain-LLM comparison judged AI-as-a-judge
```

## Command line

```bash
python -m src.demo        # full pipeline on one sample request
python -m src.evaluate    # evaluation table (with a key: + plain-LLM & AI judge)
```

## Layout

| Path | Purpose |
|------|---------|
| `data/attractions.json` | dataset: 20 cities × 30 attractions (600 total) |
| `src/models.py` | dataclasses: Attraction, Constraints, DayPlan, Itinerary |
| `src/llm_client.py` | OpenAI-compatible LLM client + `.env` loader + fallback |
| `src/parser.py` | request -> Constraints (LLM + rule fallback) |
| `src/solver.py` | greedy constraint-satisfaction selector |
| `src/route.py` | haversine distance, nearest-neighbor, 2-opt |
| `src/itinerary.py` | run the pipeline + render the itinerary |
| `src/evaluate.py` | objective metrics + plain-LLM comparison |
| `app.py` | Streamlit user interface |
