"""EventBus: pub/sub, type filtering, isolation, and ready snapshot."""
from __future__ import annotations

import threading

from app.event_bus import EventBus, FinalEvent, PartialEvent, ReadyStatusEvent


def test_pubsub_and_type_filter() -> None:
    bus = EventBus()
    seen_all: list = []
    seen_final: list = []
    unsub_all = bus.subscribe(seen_all.append)
    bus.subscribe(seen_final.append, event_types=(FinalEvent,))

    bus.publish(PartialEvent(channel="me", text="你好"))
    bus.publish(FinalEvent(channel="me", src="你好", tgt="Hello"))

    assert len(seen_all) == 2
    assert len(seen_final) == 1
    assert seen_final[0].tgt == "Hello"

    unsub_all()
    bus.publish(PartialEvent(channel="peer", text="hi"))
    assert len(seen_all) == 2


def test_subscriber_error_isolated() -> None:
    bus = EventBus()
    good: list[str] = []

    def bad(_ev) -> None:
        raise RuntimeError("boom")

    bus.subscribe(bad)
    bus.subscribe(lambda ev: good.append(ev.text))
    bus.publish(PartialEvent(channel="me", text="ok"))
    assert good == ["ok"]


def test_ready_snapshot_and_thread_safety() -> None:
    bus = EventBus()
    threads = []
    for i in range(10):
        t = threading.Thread(
            target=lambda idx=i: bus.publish(
                ReadyStatusEvent(component=f"c{idx}", status="ready", ms=1.0)
            )
        )
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    snap = bus.snapshot_ready()
    assert len(snap) == 10
    assert all(v == "ready" for v in snap.values())
