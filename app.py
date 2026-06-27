"""PlanMyTrip - Streamlit user interface.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from src.evaluate import evaluate_itinerary
from src.itinerary import plan_itinerary, render_narrative
from src.llm_client import LLMClient
from src.models import VALID_CATEGORIES, Constraints, list_cities, load_attractions
from src.parser import parse_request

st.set_page_config(page_title="PlanMyTrip", page_icon="🧭", layout="wide")

# day colors for the map (RGB)
DAY_COLORS = [
    [228, 26, 28], [55, 126, 184], [77, 175, 74],
    [152, 78, 163], [255, 127, 0], [166, 86, 40],
]


@st.cache_data
def get_data():
    att = load_attractions()
    return att, list_cities(att)


attractions, cities = get_data()
client = LLMClient()

st.title("🧭 PlanMyTrip")
st.caption("An LLM-powered, constraint-based travel planner — CPSC 481 final project")

with st.sidebar:
    st.header("Plan a trip")
    mode = st.radio(
        "Input mode",
        ["Structured", "Natural language"],
        help="Structured uses the controls below. Natural language is parsed by "
             "the LLM (or a rule-based fallback when no LLM is configured).",
    )

    if mode == "Natural language":
        request_text = st.text_area(
            "Describe your trip",
            value="3 days in Tokyo, budget $200, I love history and food, 8 hours a day",
            height=110,
        )
        constraints = source = None
    else:
        city = st.selectbox("City", cities)
        days = st.slider("Days", 1, 5, 3)
        budget = st.number_input("Budget (USD)", min_value=0, value=200, step=25)
        hours = st.slider("Hours per day", 3, 12, 8)
        interests = st.multiselect(
            "Interests", VALID_CATEGORIES, default=["history", "food"]
        )
        constraints = Constraints(city, days, float(budget), interests, float(hours))
        source = "form"

    go = st.button("Plan my trip", type="primary", use_container_width=True)

    st.divider()
    if client.available:
        st.success(f"LLM connected · {client.model}")
    else:
        st.info("No LLM configured — using the rule-based parser and template "
                "renderer. Set NRP_API_KEY to enable the LLM.")


def render_map(itin):
    """Draw each day's route as a colored path with numbered stops."""
    try:
        import pydeck as pdk
    except ImportError:
        pts = [{"lat": a.lat, "lon": a.lon} for d in itin.days for a in d.stops]
        if pts:
            st.map(pts)
        return

    path_layers, point_data = [], []
    for di, day in enumerate(itin.days):
        color = DAY_COLORS[di % len(DAY_COLORS)]
        if len(day.stops) >= 2:
            path = [[a.lon, a.lat] for a in day.stops]
            path_layers.append(
                pdk.Layer("PathLayer",
                          data=[{"path": path, "color": color}],
                          get_path="path", get_color="color",
                          width_min_pixels=3)
            )
        for oi, a in enumerate(day.stops, 1):
            point_data.append({
                "lon": a.lon, "lat": a.lat, "color": color,
                "label": f"D{day.day_index}.{oi} {a.name}",
            })
    if not point_data:
        st.info("Nothing to map.")
        return

    lat0 = sum(p["lat"] for p in point_data) / len(point_data)
    lon0 = sum(p["lon"] for p in point_data) / len(point_data)
    scatter = pdk.Layer(
        "ScatterplotLayer", data=point_data,
        get_position=["lon", "lat"], get_fill_color="color",
        get_radius=120, pickable=True,
    )
    st.pydeck_chart(pdk.Deck(
        layers=path_layers + [scatter],
        initial_view_state=pdk.ViewState(latitude=lat0, longitude=lon0, zoom=11),
        tooltip={"text": "{label}"},
        map_style=None,
    ))


if go:
    if mode == "Natural language":
        constraints, source = parse_request(request_text, cities, client)

    if not constraints or constraints.city not in cities:
        st.error("Could not determine a supported city. Try one of: "
                 + ", ".join(cities))
        st.stop()

    c = constraints.normalized()
    itin, per_day = plan_itinerary(attractions, c)
    itin.narrative = render_narrative(itin, client)
    metrics = evaluate_itinerary(itin, per_day)
    used_days = sum(1 for d in itin.days if d.stops)

    st.subheader(f"{c.days}-day trip to {c.city}")
    st.caption(f"Parsed by: {source} · interests: {', '.join(c.interests)} · "
               f"budget ${c.budget_usd:.0f} · up to {c.hours_per_day:g} h/day")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Attractions", metrics["attractions"])
    m2.metric("Total cost", f"${metrics['total_cost']:.0f}",
              f"{metrics['budget_utilization_pct']:.0f}% of budget")
    m3.metric("Interest match", f"{metrics['interest_match_pct']:.0f}%")
    m4.metric("Route saved", f"{metrics['route_reduction_pct']:.0f}%",
              f"{metrics['travel_before_km']:.0f}→{metrics['travel_after_km']:.0f} km")

    ok_budget = "✅" if metrics["within_budget"] else "❌"
    ok_time = "✅" if metrics["time_feasible"] else "❌"
    st.write(f"{ok_budget} within budget  ·  {ok_time} every day within "
             f"{c.hours_per_day:g} h (max day {metrics['max_day_hours']:g} h)")

    if used_days < c.days:
        st.info(
            f"{c.city} has {metrics['attractions']} attractions matching your filters — "
            f"they fill {used_days} of your {c.days} days. The remaining "
            f"{c.days - used_days} day(s) are left free. For fuller days, pick fewer "
            f"days, add more interests, or raise the budget."
        )

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Itinerary")
        st.markdown(itin.narrative)
        if itin.skipped:
            with st.expander(f"Left out to respect limits ({len(itin.skipped)})"):
                st.write(", ".join(a.name for a in itin.skipped))
    with right:
        st.markdown("#### Route map")
        render_map(itin)
        st.markdown("#### Per-day detail")
        for (before, after), day in zip(per_day, itin.days):
            if not day.stops:
                st.write(f"**Day {day.day_index}** — free day")
                continue
            cut = (1 - after / before) * 100 if before else 0
            st.write(
                f"**Day {day.day_index}** — {len(day.stops)} stops, "
                f"{day.visit_hours:g} h, ${day.cost_usd:.0f}, "
                f"{after:.1f} km ({cut:.0f}% shorter than unoptimized)"
            )
else:
    st.info("Set your trip in the sidebar and click **Plan my trip**.")
    st.markdown(
        "**How it works** — your request becomes structured constraints, a greedy "
        "constraint solver selects attractions under your budget and daily time "
        "limit, and each day's visit order is optimized with nearest-neighbor + "
        "2-opt to cut travel distance. The LLM handles the language in and out; the "
        "planning is done by classic AI search."
    )
