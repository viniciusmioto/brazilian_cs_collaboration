"""Tests for the shared code: population filter, API client and raw storage."""

import json

import pytest
import requests

from common import openalex
from common.checks import Audit
from common.collection import Collection
from common.openalex import OpenAlexClient, OpenAlexError, short_id
from common.settings import Settings, load_settings


class FakeReply:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = json.dumps(body)

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


@pytest.fixture
def client_with(monkeypatch):
    """A client whose HTTP replies are given by the test. Records what was sent."""

    def build(replies):
        sent, queue = [], list(replies)

        class FakeSession:
            headers = {}

            def get(self, url, params, timeout):
                sent.append((url, params))
                reply = queue.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply

        monkeypatch.setattr(openalex.time, "sleep", lambda seconds: None)
        client = OpenAlexClient("secret-key", "https://api.test", 1, max_attempts=3)
        monkeypatch.setattr(client, "_session", FakeSession)
        return client, sent

    return build


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr("common.settings.ROOT", tmp_path)
    return Settings(load_settings().config, "test")


def test_filter_narrows_the_population_without_changing_it():
    settings = load_settings()
    base = settings.works_filter()
    assert "type:article|conference-paper" in base
    assert "primary_topic.field.id:17" in base
    assert "publication_year:2015-2026" in base
    assert settings.years == list(range(2015, 2027))
    narrowed = settings.works_filter(country="BR", year=2020, subfield_id=1702)
    assert "publication_year:2020" in narrowed
    assert narrowed.endswith("authorships.countries:BR,primary_topic.subfield.id:1702")


def test_client_retries_temporary_failures(client_with):
    client, sent = client_with(
        [FakeReply(503), requests.ConnectionError(), FakeReply(200, {"meta": {"count": 1}})]
    )
    assert client.get("works", {})["response"]["meta"]["count"] == 1
    assert len(sent) == 3


def test_client_raises_instead_of_returning_zero(client_with):
    client, _ = client_with([FakeReply(500, {}), FakeReply(500, {}), FakeReply(500, {})])
    with pytest.raises(OpenAlexError):
        client.get("works", {})


def test_client_does_not_retry_a_wrong_query(client_with):
    client, sent = client_with([FakeReply(400, {"error": "bad filter"})])
    with pytest.raises(OpenAlexError, match="bad filter"):
        client.get("works", {})
    assert len(sent) == 1


def test_client_stops_when_the_daily_budget_is_used_up(client_with):
    client, sent = client_with([FakeReply(429, {}, {"Retry-After": "40000"})])
    with pytest.raises(OpenAlexError, match="budget"):
        client.get("works", {})
    assert len(sent) == 1


def test_client_backs_off_when_the_api_suggests_too_short_a_wait(client_with, monkeypatch):
    client, _ = client_with(
        [FakeReply(429, {}, {"Retry-After": "1"})] * 2 + [FakeReply(200, {"meta": {}})]
    )
    waits = []
    monkeypatch.setattr(openalex.time, "sleep", waits.append)
    client.get("works", {})
    assert waits == [2, 4]


def test_pages_follow_the_cursor_to_the_end(client_with):
    client, sent = client_with(
        [
            FakeReply(200, {"meta": {"next_cursor": "b"}, "results": [1]}),
            FakeReply(200, {"meta": {"next_cursor": "c"}, "results": [2]}),
            FakeReply(200, {"meta": {"next_cursor": None}, "results": []}),
        ]
    )
    pages = list(client.pages("works", {"filter": "x"}))
    assert [p["response"]["results"] for p in pages] == [[1], [2], []]
    assert [params["cursor"] for _, params in sent] == ["*", "b", "c"]


def test_key_is_never_stored(client_with):
    client, _ = client_with([FakeReply(200, {"meta": {}})])
    assert "secret-key" not in json.dumps(client.get("works", {"filter": "x"}))


def test_interrupted_part_leaves_no_file_and_can_be_resumed(settings, tmp_path):
    collection = Collection(settings, "sample", tmp_path)

    def broken():
        yield {"n": 1}
        raise OpenAlexError("connection lost")

    with pytest.raises(OpenAlexError):
        collection.save_part("one", broken())
    assert not collection.part_file("one").exists()
    assert collection.save_part("one", [{"name": "Sant'Ana"}]) is True
    assert collection.save_part("one", [{"name": "other"}]) is False
    assert list(collection.read_part("one")) == [{"name": "Sant'Ana"}]


def test_changed_population_cannot_be_mixed_into_a_collection(settings, tmp_path):
    collection = Collection(settings, "sample", tmp_path)
    collection.require_same_population()
    collection.require_same_population()  # same settings: fine
    settings.config["population"]["last_year"] = 2024
    with pytest.raises(RuntimeError, match="other settings"):
        collection.require_same_population()


def test_audit_detects_differences():
    audit = Audit()
    audit.equal("same", 5, 5)
    audit.equal("different", 5, 6)
    audit.close("near", 1000, 1001, tolerance=0.01)
    audit.none("problems", ["x"])
    assert [r.description for r in audit.failures] == ["different", "problems"]


def test_short_id():
    assert short_id("https://openalex.org/subfields/1702") == "1702"
    assert short_id("2019") == "2019"
    assert short_id(None) is None
