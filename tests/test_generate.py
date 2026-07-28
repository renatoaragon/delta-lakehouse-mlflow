"""The generator is the foundation of every downstream test, so its contract
is pinned here: deterministic, well-formed, and internally consistent."""
from lakehouse.generate import EVENT_TYPES, generate_events


def test_deterministic_given_seed():
    a = generate_events(n_users=50, days=30, seed=7)
    b = generate_events(n_users=50, days=30, seed=7)
    assert a == b


def test_every_user_starts_with_a_signup():
    events = generate_events(n_users=100, days=40, seed=1)
    by_user: dict[str, list[dict]] = {}
    for e in events:
        by_user.setdefault(e["user_id"], []).append(e)
    assert len(by_user) == 100
    # Events come back globally time-sorted, so each user's first is their
    # earliest, which must be the signup.
    for user_events in by_user.values():
        assert user_events[0]["event_type"] == "signup"


def test_event_types_known_and_sorted_by_time():
    events = generate_events(n_users=30, days=20, seed=3)
    assert events, "generator produced no events"
    assert all(e["event_type"] in EVENT_TYPES for e in events)
    times = [e["event_time"] for e in events]
    assert times == sorted(times)


def test_cancellation_implies_a_subscription():
    events = generate_events(n_users=200, days=60, seed=42)
    started = {e["user_id"] for e in events if e["event_type"] == "subscription_started"}
    cancelled = {e["user_id"] for e in events if e["event_type"] == "subscription_cancelled"}
    assert cancelled, "expected some churn in the sample"
    # No one cancels a subscription they never started.
    assert cancelled <= started
