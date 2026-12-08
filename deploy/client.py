"""Minimal, idempotent Fabric REST + OneLake client used by the deploy commands.

Auth: the Azure CLI session of the person running the command (`az login`). The ML experiment and model
items do not support service principals, so the deploy must run as a user. No secret is read, written or
logged; tokens stay in memory.
"""
from __future__ import annotations

import base64
import json
import subprocess
import time
from typing import Any, Callable, Iterable

import requests

API = "https://api.fabric.microsoft.com/v1"
ONELAKE = "https://onelake.dfs.fabric.microsoft.com"
_TOKENS: dict[str, tuple[str, float]] = {}
_EXPIRY_MARGIN = 300  # refresh this many seconds before the token itself expires


def _expiry(tok: str) -> float:
    """The token's own `exp` claim. `az` can hand back a token that has been alive for most of its hour, so the
    fetch time says nothing about when it dies. An unreadable token is trusted for 10 minutes only."""
    try:
        payload = tok.split(".")[1]
        return float(json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["exp"])
    except (IndexError, ValueError, KeyError, TypeError):
        return time.time() + 600


def token(resource: str = "https://api.fabric.microsoft.com") -> str:
    cached = _TOKENS.get(resource)
    if cached and cached[1] > time.time():
        return cached[0]
    tok = subprocess.run(
        ["az", "account", "get-access-token", "--resource", resource, "--query", "accessToken", "-o", "tsv"],
        capture_output=True, text=True, check=True, shell=True,
    ).stdout.strip()
    _TOKENS[resource] = (tok, _expiry(tok) - _EXPIRY_MARGIN)
    return tok


def b64(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return base64.b64encode(data).decode("ascii")


class FabricError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Fabric:
    def __init__(
        self,
        log: Callable[[str], None] = print,
        session=None,
        token_fn: Callable[..., str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.log = log
        self.s = session or requests.Session()
        self._token = token_fn or token
        self._sleep = sleep

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token()}", "Content-Type": "application/json"}

    def whoami(self) -> dict:
        out = subprocess.run(["az", "account", "show", "-o", "json"], capture_output=True, text=True, check=True, shell=True).stdout
        info = json.loads(out)
        return {"user": info["user"]["name"], "tenant": info["tenantId"]}

    def _send(self, method: str, url: str, **kw):
        """One HTTP call that survives brief network failures (DNS or connection drops), which would otherwise kill a long deploy."""
        for attempt in range(6):
            try:
                return self.s.request(method, url, **kw)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == 5:
                    raise
                self.log(f"network error ({type(exc).__name__}); retrying {method} in {min(5 * (attempt + 1), 30)} s")
                self._sleep(min(5 * (attempt + 1), 30))

    def request(self, method: str, path: str, body: Any = None, ok: Iterable[int] = (200, 201, 202, 204), wait_lro: bool = True):
        url = path if path.startswith("http") else f"{API}{path}"
        r = None
        for attempt in range(6):
            r = self._send(method, url, headers=self._headers(), data=json.dumps(body) if body is not None else None, timeout=300)
            if r.status_code == 429 or r.status_code >= 500:
                self._sleep(min(int(r.headers.get("Retry-After", 5 * (attempt + 1))), 60))
                continue
            break
        if r.status_code not in tuple(ok):
            raise FabricError(f"{method} {path} -> {r.status_code}: {r.text[:1500]}", status=r.status_code)
        if wait_lro and r.status_code == 202 and "Location" in r.headers:
            return self._wait_lro(r)
        return r

    def _wait_lro(self, r) -> Any:
        loc = r.headers["Location"]
        delay = int(r.headers.get("Retry-After", 3))
        for _ in range(900):
            self._sleep(max(delay, 2))
            p = self._send("GET", loc, headers=self._headers(), timeout=300)
            if p.status_code == 202:
                continue
            if p.status_code >= 400:
                raise FabricError(f"LRO poll {p.status_code}: {p.text[:1500]}", status=p.status_code)
            try:
                st = p.json().get("status")
            except Exception:
                return p
            if st in ("Running", "NotStarted"):
                delay = int(p.headers.get("Retry-After", 3))
                continue
            if st == "Failed":
                raise FabricError(f"LRO failed: {p.text[:1500]}")
            if st == "Succeeded":
                res = self._send("GET", loc.rstrip("/") + "/result", headers=self._headers(), timeout=300)
                return res if res.status_code == 200 else p
            return p
        raise FabricError("LRO timeout")

    def get(self, path: str, retry_404: bool = False, **kw):
        """GET and return JSON. With retry_404, a transient 404 (seen on environment publish status) is retried up to 5 times."""
        attempts = 5 if retry_404 else 1
        for attempt in range(attempts):
            try:
                return self.request("GET", path, **kw).json()
            except FabricError as exc:
                if exc.status != 404 or attempt == attempts - 1:
                    raise
                self._sleep(min(5 * (attempt + 1), 20))

    def list(self, path: str) -> list[dict]:
        out, url = [], path
        while url:
            j = self.get(url)
            out += j.get("value", [])
            tok = j.get("continuationToken")
            url = f"{path}{'&' if '?' in path else '?'}continuationToken={tok}" if tok else None
        return out

    # ------------------------------------------------------------ workspaces
    def find_workspace(self, name: str) -> dict | None:
        return next((w for w in self.list("/workspaces") if w["displayName"] == name), None)

    def ensure_workspace(self, name: str, capacity_id: str, description: str = "") -> dict:
        ws = self.find_workspace(name)
        if not ws:
            ws = self.request("POST", "/workspaces", {"displayName": name, "capacityId": capacity_id, "description": description}, ok=(201,)).json()
            self.log(f"created workspace {name} {ws['id']}")
        elif ws.get("capacityId") != capacity_id:
            self.request("POST", f"/workspaces/{ws['id']}/assignToCapacity", {"capacityId": capacity_id}, ok=(200, 202))
            self.log(f"moved workspace {name} to capacity {capacity_id}")
        return self.get(f"/workspaces/{ws['id']}")

    def delete_workspace(self, ws: str) -> None:
        self.request("DELETE", f"/workspaces/{ws}")

    def ensure_folder(self, ws: str, name: str) -> dict:
        for folder in self.list(f"/workspaces/{ws}/folders"):
            if folder["displayName"] == name:
                return folder
        folder = self.request("POST", f"/workspaces/{ws}/folders", {"displayName": name}, ok=(200, 201)).json()
        self.log(f"created folder {name} {folder['id']}")
        return folder

    # ----------------------------------------------------------------- items
    def items(self, ws: str, type_: str | None = None) -> list[dict]:
        return self.list(f"/workspaces/{ws}/items" + (f"?type={type_}" if type_ else ""))

    def find_item(self, ws: str, name: str, type_: str | None = None) -> dict | None:
        return next((i for i in self.items(ws, type_) if i["displayName"] == name), None)

    def create_item(self, ws: str, name: str, type_: str, definition: dict | None = None, extra: dict | None = None) -> dict:
        body: dict[str, Any] = {"displayName": name, "type": type_}
        if definition:
            body["definition"] = definition
        if extra:
            body.update(extra)
        r = self.request("POST", f"/workspaces/{ws}/items", body)
        try:
            j = r.json()
            if isinstance(j, dict) and "id" in j:
                return j
        except Exception:
            pass
        for _ in range(30):
            it = self.find_item(ws, name, type_)
            if it:
                return it
            self._sleep(3)
        raise FabricError(f"item {name} not found after create")

    def ensure_item(self, ws: str, name: str, type_: str, definition: dict | None = None, extra: dict | None = None) -> dict:
        it = self.find_item(ws, name, type_)
        if it:
            if definition:
                self.update_definition(ws, it["id"], definition)
            self.log(f"updated {type_} {name} {it['id']}")
            return it
        it = self.create_item(ws, name, type_, definition, extra)
        self.log(f"created {type_} {name} {it['id']}")
        return it

    def update_definition(self, ws: str, item_id: str, definition: dict):
        self.request("POST", f"/workspaces/{ws}/items/{item_id}/updateDefinition", {"definition": definition})

    def get_definition(self, ws: str, item_id: str, fmt: str | None = None) -> dict:
        q = f"?format={fmt}" if fmt else ""
        return self.request("POST", f"/workspaces/{ws}/items/{item_id}/getDefinition{q}").json()["definition"]

    def delete_item(self, ws: str, item_id: str):
        self.request("DELETE", f"/workspaces/{ws}/items/{item_id}")

    def recoverable_items(self, ws: str) -> list[dict]:
        """Soft-deleted items still in their retention period."""
        return self.list(f"/workspaces/{ws}/recoverableItems")

    def purge_item(self, ws: str, item_id: str) -> None:
        """Permanently delete a soft-deleted item (workspace admin). A 404 means there is nothing left to purge."""
        try:
            self.request("DELETE", f"/workspaces/{ws}/recoverableItems/{item_id}")
        except FabricError as exc:
            if exc.status != 404:
                raise

    # ------------------------------------------------------------------ jobs
    def job_instances(self, ws: str, item_id: str) -> list[dict]:
        return self.get(f"/workspaces/{ws}/items/{item_id}/jobs/instances").get("value", [])

    def start_job(self, ws: str, item_id: str, job_type: str, execution_data: dict | None = None) -> str:
        body = {"executionData": execution_data} if execution_data else None
        r = self.request("POST", f"/workspaces/{ws}/items/{item_id}/jobs/instances?jobType={job_type}", body, ok=(202,), wait_lro=False)
        return r.headers["Location"]

    def wait_job(self, loc: str, poll: int = 15, timeout: int = 3600) -> dict:
        waited = bad = 0
        while waited < timeout:
            self._sleep(poll)
            waited += poll
            r = self._send("GET", loc, headers=self._headers(), timeout=120)
            if r.status_code == 200:
                bad = 0
                j = r.json()
                if j.get("status") in ("Completed", "Failed", "Cancelled", "Deduped"):
                    return j
                continue
            # A poll that is not a status must never be read as "still running": it would spin until the timeout.
            bad += 1
            if r.status_code == 401:
                _TOKENS.clear()  # fetch a fresh token on the next poll
            if bad >= 5 or r.status_code not in (401, 429) and r.status_code < 500:
                raise FabricError(f"job poll {loc} -> {r.status_code}: {r.text[:300]}", status=r.status_code)
        raise FabricError(f"job timeout after {timeout}s: {loc}")

    def run_job(self, ws: str, item_id: str, job_type: str, execution_data: dict | None = None, poll: int = 15, timeout: int = 3600) -> dict:
        loc = self.start_job(ws, item_id, job_type, execution_data)
        j = self.wait_job(loc, poll, timeout)
        j["location"] = loc
        return j

    # -------------------------------------------------------------- OneLake
    def _dfs(self, method: str, url: str, data: bytes | None = None, headers: dict | None = None, ok=(200, 201, 202)):
        h = {"Authorization": f"Bearer {self._token('https://storage.azure.com')}", "x-ms-version": "2023-11-03"}
        h.update(headers or {})
        r = None
        for attempt in range(4):
            try:
                r = requests.request(method, url, headers=h, data=data, timeout=600)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 3:
                    raise
                self._sleep(3 * (attempt + 1))
                continue
            if r.status_code in (429, 500, 503):
                self._sleep(3 * (attempt + 1))
                continue
            break
        if r.status_code not in ok:
            raise FabricError(f"{method} {url} -> {r.status_code}: {r.text[:500]}", status=r.status_code)
        return r

    def onelake_mkdir(self, ws: str, item: str, path: str):
        self._dfs("PUT", f"{ONELAKE}/{ws}/{item}/{path}?resource=directory", ok=(200, 201, 409))

    def onelake_upload(self, ws: str, item: str, path: str, data: bytes, chunk: int = 32 * 1024 * 1024):
        base = f"{ONELAKE}/{ws}/{item}/{path}"
        self._dfs("PUT", base + "?resource=file")
        pos = 0
        while pos < len(data):
            part = data[pos:pos + chunk]
            last = pos + len(part) >= len(data)
            flush = "&flush=true&close=true" if last else ""
            self._dfs("PATCH", f"{base}?action=append&position={pos}{flush}", data=part, headers={"Content-Type": "application/octet-stream"}, ok=(200, 202))
            pos += len(part)

    def onelake_list(self, ws: str, item: str, path: str, recursive: bool = False) -> list[dict]:
        url = f"{ONELAKE}/{ws}?resource=filesystem&recursive={str(recursive).lower()}&directory={item}/{path}"
        return self._dfs("GET", url, ok=(200, 404)).json().get("paths", [])

    def onelake_read(self, ws: str, item: str, path: str) -> bytes:
        return self._dfs("GET", f"{ONELAKE}/{ws}/{item}/{path}").content

    def onelake_delete(self, ws: str, item: str, path: str):
        self._dfs("DELETE", f"{ONELAKE}/{ws}/{item}/{path}?recursive=true", ok=(200, 202, 404))
