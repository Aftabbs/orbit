"""
Tests for PineconeStore.

The Pinecone client is synchronous, so every call made from an ``async def`` store
method has to run off the event loop, and waiting for a new index must not sleep
the loop. Otherwise one slow network round trip freezes every other request the
server is handling.
"""

import asyncio
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT_DIR = Path(__file__).parent.absolute()
SERVER_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SERVER_DIR))

from vector_stores.base.base_store import StoreConfig, StoreStatus
from vector_stores.implementations.pinecone_store import PineconeStore


class _SlowIndex:
    """Index stand-in whose every call blocks its thread, like a slow network round trip."""

    def __init__(self, client, name):
        self._client = client
        self._config = SimpleNamespace(index_name=name)

    def upsert(self, **kwargs):
        self._client._block("upsert")

    def query(self, **kwargs):
        self._client._block("query")
        return {"matches": []}

    def fetch(self, **kwargs):
        self._client._block("fetch")
        return {"vectors": {}}

    def delete(self, **kwargs):
        self._client._block("delete")

    def describe_index_stats(self):
        self._client._block("describe_index_stats")
        return {"total_vector_count": 1}


class _SlowClient:
    DELAY = 0.2

    def __init__(self, ready_after=0):
        self.calls = []
        self.describe_calls = 0
        self.ready_after = ready_after

    def _block(self, name):
        self.calls.append(name)
        time.sleep(self.DELAY)

    def Index(self, name):
        self._block("Index")
        return _SlowIndex(self, name)

    def list_indexes(self):
        self._block("list_indexes")
        return [SimpleNamespace(name="docs")]

    def describe_index(self, name):
        self._block("describe_index")
        self.describe_calls += 1
        if name != "docs" and self.describe_calls <= self.ready_after:
            raise RuntimeError("index does not exist yet")
        return SimpleNamespace(
            dimension=2, metric="cosine", host="h", status={"ready": True},
        )

    def create_index(self, **kwargs):
        self._block("create_index")

    def delete_index(self, name):
        self._block("delete_index")


async def _ticks_while(operation):
    """Count how often the event loop runs while `operation` is awaited."""
    ticks = 0
    running = True

    async def ticker():
        nonlocal ticks
        while running:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0)
    try:
        await operation()
    finally:
        running = False
        await task
    return ticks


@pytest.fixture(autouse=True)
def _fake_pinecone_module(monkeypatch):
    module = types.ModuleType("pinecone")
    module.Pinecone = lambda **kwargs: _SlowClient()
    module.ServerlessSpec = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "pinecone", module)


def _connected_store():
    store = PineconeStore(StoreConfig(name="test", connection_params={"api_key": "k"}))
    store._client = _SlowClient()
    store.status = StoreStatus.CONNECTED
    return store


@pytest.mark.parametrize("operation", [
    "add_vectors",
    "search_vectors",
    "get_vector",
    "update_vector",
    "delete_vector",
    "list_collections",
    "collection_exists",
    "create_collection",
    "delete_collection",
    "clear_collection",
    "get_collection_info",
])
@pytest.mark.asyncio
async def test_pinecone_calls_do_not_block_the_event_loop(operation):
    """A slow Pinecone round trip must not freeze every other request on the server."""
    store = _connected_store()
    calls = {
        "add_vectors": lambda: store.add_vectors(vectors=[[0.1, 0.2]], ids=["a"], collection_name="docs"),
        "search_vectors": lambda: store.search_vectors(query_vector=[0.1, 0.2], collection_name="docs"),
        "get_vector": lambda: store.get_vector(vector_id="a", collection_name="docs"),
        "update_vector": lambda: store.update_vector(vector_id="a", vector=[0.1, 0.2], collection_name="docs"),
        "delete_vector": lambda: store.delete_vector(vector_id="a", collection_name="docs"),
        "list_collections": lambda: store.list_collections(),
        "collection_exists": lambda: store.collection_exists("docs"),
        "create_collection": lambda: store.create_collection("new_docs", dimension=2),
        "delete_collection": lambda: store.delete_collection("docs"),
        "clear_collection": lambda: store.clear_collection("docs"),
        "get_collection_info": lambda: store.get_collection_info("docs"),
    }
    ticks = await _ticks_while(calls[operation])

    assert store._client.calls, f"{operation} never reached the client"
    # Each operation blocks for at least 0.2 s. A free loop ticks every 10 ms; a blocked one ticks about once.
    assert ticks >= 8, f"{operation} blocked the event loop (ticks={ticks})"


@pytest.mark.asyncio
async def test_waiting_for_a_new_index_does_not_sleep_the_event_loop():
    """create_collection polls until the index is ready; the wait must not freeze the loop."""

    class _SlowToStart(_SlowClient):
        def describe_index(self, name):
            self._block("describe_index")
            self.describe_calls += 1
            # Not found for collection_exists, then not ready once, then ready.
            if self.describe_calls == 1:
                raise RuntimeError("not found")
            ready = self.describe_calls >= 3
            return SimpleNamespace(dimension=2, metric="cosine", host="h", status={"ready": ready})

    store = _connected_store()
    store._client = _SlowToStart()

    ticks = await _ticks_while(lambda: store.create_collection("new_docs", dimension=2))

    assert store._client.describe_calls == 3
    # About 1.6 s in total (four calls at 0.2 s plus one 1 s wait); a blocked loop ticks a handful of times.
    assert ticks >= 50, f"create_collection blocked the event loop (ticks={ticks})"
