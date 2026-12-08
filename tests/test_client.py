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
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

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


def test_purge_item_deletes_from_recoverable_items_and_tolerates_404():
    fc, session, _ = make([FakeResponse(204)])
    fc.purge_item("ws", "item-1")
    assert session.calls == [("DELETE", "https://api.fabric.microsoft.com/v1/workspaces/ws/recoverableItems/item-1")]
    fc, session, _ = make([FakeResponse(404)])  # item recovery off, or already purged: nothing left to do
    fc.purge_item("ws", "item-1")


def test_recoverable_items_lists_soft_deleted_items():
    fc, session, _ = make([FakeResponse(200, {"value": [{"id": "x", "displayName": "exp", "type": "MLExperiment"}]})])
    assert fc.recoverable_items("ws")[0]["id"] == "x"
    assert session.calls[0][1].endswith("/workspaces/ws/recoverableItems")


def test_request_retries_a_network_error_then_succeeds():
    import requests

    fc, session, sleeps = make([requests.ConnectionError("getaddrinfo failed"), FakeResponse(200, {"value": []})])
    assert fc.get("/workspaces") == {"value": []}
    assert len(session.calls) == 2 and len(sleeps) == 1


def test_request_raises_after_repeated_network_errors():
    import requests

    fc, session, _ = make([requests.ConnectionError("down")] * 6)
    with pytest.raises(requests.ConnectionError):
        fc.get("/workspaces")
    assert len(session.calls) == 6


def test_lro_poll_survives_a_network_error():
    import requests

    fc, session, _ = make([
        FakeResponse(202, headers={"Location": "https://x/op/1", "Retry-After": "1"}),
        requests.ConnectionError("getaddrinfo failed"),
        FakeResponse(200, {"status": "Succeeded"}),
        FakeResponse(200, {"id": "abc"}),
    ])
    assert fc.request("POST", "/workspaces", {"displayName": "w"}).json() == {"id": "abc"}


def test_wait_job_survives_a_network_error():
    import requests

    fc, session, _ = make([requests.ConnectionError("blip"), FakeResponse(200, {"status": "Completed"})])
    assert fc.wait_job("https://x/job", poll=1)["status"] == "Completed"
