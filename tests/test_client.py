import json

import pytest

from deploy.client import Fabric, FabricError


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self._body = {} if body is None else body
        self.headers = headers or {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, headers=None, data=None, timeout=None):
        self.calls.append((method, url))
        return self.responses.pop(0)

    def get(self, url, headers=None, timeout=None):
        return self.request("GET", url)


def make(responses):
    sleeps = []
    session = FakeSession(responses)
    fc = Fabric(log=lambda _m: None, session=session, token_fn=lambda *_: "tok", sleep=sleeps.append)
    return fc, session, sleeps


def test_request_retries_429_then_succeeds():
    fc, session, sleeps = make([FakeResponse(429, headers={"Retry-After": "1"}), FakeResponse(200, {"value": [1]})])
    assert fc.get("/workspaces") == {"value": [1]}
    assert len(session.calls) == 2 and sleeps == [1]


def test_lro_polls_until_succeeded():
    fc, session, _ = make([
        FakeResponse(202, headers={"Location": "https://x/op/1", "Retry-After": "1"}),
        FakeResponse(200, {"status": "Running"}),
        FakeResponse(200, {"status": "Succeeded"}),
        FakeResponse(200, {"id": "abc"}),
    ])
    result = fc.request("POST", "/workspaces", {"displayName": "w"})
    assert result.json() == {"id": "abc"}
    assert len(session.calls) == 4 and session.calls[-1][1].endswith("/op/1/result")


def test_ensure_item_returns_existing_without_create():
    existing = {"id": "i1", "displayName": "nb", "type": "Notebook"}
    fc, session, _ = make([FakeResponse(200, {"value": [existing]})])
    assert fc.ensure_item("ws", "nb", "Notebook") == existing
    assert [m for m, _ in session.calls] == ["GET"]


def test_transient_404_retried_then_succeeds():
    fc, session, sleeps = make([FakeResponse(404), FakeResponse(404), FakeResponse(200, {"ok": 1})])
    assert fc.get("/x", retry_404=True) == {"ok": 1}
    assert len(session.calls) == 3 and len(sleeps) == 2


def test_transient_404_retried_then_raises_after_five():
    fc, session, _ = make([FakeResponse(404)] * 5)
    with pytest.raises(FabricError) as err:
        fc.get("/x", retry_404=True)
    assert err.value.status == 404 and len(session.calls) == 5


def test_404_without_retry_flag_raises_immediately():
    fc, session, _ = make([FakeResponse(404)])
    with pytest.raises(FabricError):
        fc.get("/x")
    assert len(session.calls) == 1


def test_ensure_folder_creates_when_missing_and_reuses_when_present():
    fc, session, _ = make([FakeResponse(200, {"value": []}), FakeResponse(201, {"id": "f1", "displayName": "_ops"})])
    assert fc.ensure_folder("ws", "_ops")["id"] == "f1"
    assert [m for m, _ in session.calls] == ["GET", "POST"]
    fc, session, _ = make([FakeResponse(200, {"value": [{"id": "f1", "displayName": "_ops"}]})])
    assert fc.ensure_folder("ws", "_ops")["id"] == "f1"
    assert [m for m, _ in session.calls] == ["GET"]
