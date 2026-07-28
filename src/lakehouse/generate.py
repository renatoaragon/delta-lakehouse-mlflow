"""Synthetic subscription-SaaS product events.

Deterministic given a seed, so the whole pipeline and its tests reproduce
exactly. No wall-clock and no randomness that is not seeded.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

EVENT_TYPES = (
    "signup",
    "login",
    "feature_used",
    "subscription_started",
    "subscription_cancelled",
)
PLANS = ("basic", "pro", "team")
FEATURES = ("export", "dashboard", "share", "invite", "report")
COUNTRIES = ("PT", "ES", "BR", "FR", "DE")


def generate_events(
    n_users: int = 200, days: int = 60, seed: int = 42, start: str = "2026-01-01"
) -> list[dict]:
    """Generate a deterministic stream of product events for ``n_users``.

    Each user signs up on some day, then logs in and uses features. A share of
    users start a subscription, and a smaller share of those later cancel it,
    the churn signal the ML stage will learn. Events are returned in
    ``event_time`` order.
    """
    rnd = random.Random(seed)
    start_dt = datetime.fromisoformat(start)
    window_end = start_dt + timedelta(days=days)
    events: list[dict] = []
    counter = 0

    def emit(user_id, etype, when, plan=None, feature=None, country=None):
        nonlocal counter
        counter += 1
        events.append(
            {
                "event_id": f"e{counter:07d}",
                "user_id": user_id,
                "event_type": etype,
                "event_time": when.isoformat(timespec="seconds"),
                "plan": plan,
                "feature": feature,
                "country": country,
            }
        )

    for i in range(n_users):
        user_id = f"u{i:05d}"
        country = rnd.choice(COUNTRIES)
        signup_day = rnd.randint(0, max(0, days - 1))
        signup_at = start_dt + timedelta(days=signup_day, hours=rnd.randint(8, 20))
        emit(user_id, "signup", signup_at, country=country)

        plan = None
        sub_at = None
        subscribed = rnd.random() < 0.45
        if subscribed:
            plan = rnd.choice(PLANS)
            sub_at = signup_at + timedelta(days=rnd.randint(0, 3), hours=1)
            emit(user_id, "subscription_started", sub_at, plan=plan)

        # Activity over a random number of days after signup.
        active_days = rnd.randint(0, days - signup_day)
        for d in range(active_days):
            day_at = signup_at + timedelta(days=d + 1, hours=rnd.randint(8, 21))
            if day_at >= window_end:
                break
            if rnd.random() < 0.8:
                emit(user_id, "login", day_at, country=country)
            if rnd.random() < 0.5:
                emit(
                    user_id,
                    "feature_used",
                    day_at + timedelta(minutes=5),
                    feature=rnd.choice(FEATURES),
                )

        # Churn: some subscribers cancel before the window ends.
        if subscribed and rnd.random() < 0.3:
            cancel_at = sub_at + timedelta(days=rnd.randint(5, max(6, active_days + 1)))
            if cancel_at < window_end:
                emit(user_id, "subscription_cancelled", cancel_at, plan=plan)

    events.sort(key=lambda e: e["event_time"])
    return events


def write_jsonl(events: list[dict], path: str) -> str:
    """Write events as JSON lines, creating parent directories as needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    return str(out)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Generate synthetic product events (JSONL).")
    p.add_argument("--users", type=int, default=200)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", default="2026-01-01")
    p.add_argument("--out", default="lakehouse_data/raw/events.jsonl")
    a = p.parse_args()
    evts = generate_events(a.users, a.days, a.seed, a.start)
    dest = write_jsonl(evts, a.out)
    print(f"wrote {len(evts)} events to {dest}")
