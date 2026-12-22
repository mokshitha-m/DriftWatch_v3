"""Small Python client for the DriftWatch service (used by the dashboard, demos and tests)."""

import requests


class DriftWatchError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class DriftWatchClient:
    def __init__(self, base_url="http://127.0.0.1:8000", api_key=None, timeout=30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        if api_key:
            self.session.headers["X-API-Key"] = api_key

    def _call(self, method, path, **kwargs):
        try:
            resp = self.session.request(method, self.base_url + path, timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise DriftWatchError(f"Cannot reach DriftWatch service at {self.base_url}: {exc}")
        try:
            data = resp.json()
        except ValueError:
            data = {"error": resp.text[:200]}
        if resp.status_code >= 400:
            raise DriftWatchError(data.get("error", f"HTTP {resp.status_code}"), resp.status_code)
        return data

    @staticmethod
    def _rows(df):
        return df.astype(object).where(df.notna(), None).to_dict(orient="records")

    def health(self):
        return self._call("GET", "/health")

    def is_up(self):
        try:
            self.health()
            return True
        except DriftWatchError:
            return False

    def create_monitor(self, name, reference_df, config=None):
        return self._call("POST", "/monitors", json={
            "name": name, "reference": self._rows(reference_df), "config": config or {}})

    def list_monitors(self):
        return self._call("GET", "/monitors")["monitors"]

    def get_monitor(self, monitor_id):
        return self._call("GET", f"/monitors/{monitor_id}")

    def delete_monitor(self, monitor_id):
        return self._call("DELETE", f"/monitors/{monitor_id}")

    def ingest(self, monitor_id, df):
        return self._call("POST", f"/monitors/{monitor_id}/ingest", json={"rows": self._rows(df)})

    def send_labels(self, monitor_id, ids, labels):
        payload = [{"id": str(i), "label": l} for i, l in zip(ids, labels)]
        return self._call("POST", f"/monitors/{monitor_id}/labels", json={"labels": payload})

    def history(self, monitor_id, limit=400):
        return self._call("GET", f"/monitors/{monitor_id}/history", params={"limit": limit})["history"]

    def alerts(self, monitor_id, since_id=0, limit=200):
        return self._call("GET", f"/monitors/{monitor_id}/alerts",
                          params={"since_id": since_id, "limit": limit})["alerts"]

    def performance(self, monitor_id, limit=200):
        return self._call("GET", f"/monitors/{monitor_id}/performance",
                          params={"limit": limit})["performance"]

    def test_alert(self, monitor_id):
        return self._call("POST", f"/monitors/{monitor_id}/test-alert", json={})
