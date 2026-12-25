"""The live stream: whom a message reaches, and what happens when somebody opens it again and again."""

import asyncio
import json
from uuid import uuid4

import pytest

from thaman.stream.hub import MOST_STREAMS, Hub, Reader


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Hub:
    monkeypatch.setattr(
        Hub, "_listen", lambda self: None
    )  # no database: the messages are handed out by the test
    return Hub()


def test_a_message_reaches_everybody_at_that_desk_and_nobody_else(hub: Hub) -> None:
    async def look() -> None:
        desk, other = uuid4(), uuid4()
        mine, too, theirs = Reader(desk), Reader(desk), Reader(other)
        for reader in (mine, too, theirs):
            hub.add(reader)
        hub.hand_out(json.dumps({"desk": str(desk), "event": "changed", "topics": ["today"]}))
        assert await mine.next(1) == await too.next(1) == {"event": "changed", "topics": ["today"]}
        assert await theirs.next(0.01) is None
        hub.remove(theirs)
        assert hub.desks() == [desk]

    asyncio.run(look())


def test_the_oldest_stream_hangs_up_when_a_desk_has_too_many(hub: Hub) -> None:
    async def look() -> None:
        desk = uuid4()
        readers = [Reader(desk) for _ in range(MOST_STREAMS + 1)]
        for reader in readers:
            hub.add(reader)
        assert await readers[0].next(1) == {"event": "gone"}
        assert [await reader.next(0.01) for reader in readers[1:]] == [None] * MOST_STREAMS

    asyncio.run(look())
