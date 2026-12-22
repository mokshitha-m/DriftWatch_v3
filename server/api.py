"""
HTTP API for the DriftWatch monitoring service (Starlette; already installed with Streamlit).

    GET    /health
    POST   /monitors                       create a monitor from reference data
    GET    /monitors                       list monitors with status summaries
    GET    /monitors/{id}                  full status
    DELETE /monitors/{id}
    POST   /monitors/{id}/ingest           {"rows": [...]}  -> drift result + new alerts
    POST   /monitors/{id}/labels           {"labels": [{"id": ..., "label": ...}]}
    GET    /monitors/{id}/history?limit=
    GET    /monitors/{id}/alerts?since_id=&limit=
    GET    /monitors/{id}/performance?limit=
    POST   /monitors/{id}/test-alert       send a test notification to the monitor's webhook
"""

import asyncio
import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import __version__
from .service import MonitorService, ServiceError, read_reference, to_jsonable

log = logging.getLogger("driftwatch.api")


def create_app(data_dir=None, api_key=None, heartbeat_interval=10.0, notifier_kwargs=None):
    data_dir = Path(data_dir or os.environ.get("DRIFTWATCH_DATA_DIR", "data"))
    api_key = api_key if api_key is not None else os.environ.get("DRIFTWATCH_API_KEY") or None
    service = MonitorService(data_dir, notifier_kwargs)

    # ------------------------------------------------------------------ plumbing
    def respond(data, status=200):
        return JSONResponse(to_jsonable(data), status_code=status)

    def endpoint(fn, has_body=False, public=False):
        """Wrap a sync handler: auth, JSON parsing, threadpool execution, error mapping."""
        async def handler(request: Request):
            if api_key and not public:
                supplied = request.headers.get("x-api-key", "")
                if not secrets.compare_digest(supplied.encode(), api_key.encode()):
                    return respond({"error": "Invalid or missing API key"}, 401)
            body = None
            if has_body:
                raw = await request.body()
                try:
                    body = json.loads(raw) if raw else {}
                except ValueError:
                    return respond({"error": "Request body must be valid JSON"}, 400)
                if not isinstance(body, dict):
                    return respond({"error": "Request body must be a JSON object"}, 400)
            try:
                result = await run_in_threadpool(fn, request, body)
                if isinstance(result, tuple):
                    return respond(result[0], result[1])
                return respond(result)
            except ServiceError as exc:
                return respond({"error": str(exc)}, exc.status)
            except Exception:
                log.exception("unhandled error in %s", fn.__name__)
                return respond({"error": "Internal server error"}, 500)
        return handler

    def int_param(request, name, default, lo=0, hi=100000):
        try:
            return max(lo, min(hi, int(request.query_params.get(name, default))))
        except ValueError:
            raise ServiceError(f"Query parameter '{name}' must be an integer", 400)

    # ------------------------------------------------------------------ handlers
    def health(request, body):
        return {"status": "ok", "version": __version__, "monitors": len(service.monitors),
                "notifications_sent": service.notifier.sent, "notifications_failed": service.notifier.failed}

    def create_monitor(request, body):
        reference = read_reference(body)
        rt = service.create_monitor(body.get("name"), reference, body.get("config") or {})
        return rt.status(), 201

    def list_monitors(request, body):
        return {"monitors": service.summaries()}

    def get_monitor(request, body):
        return service.get(request.path_params["monitor_id"]).status()

    def delete_monitor(request, body):
        service.delete(request.path_params["monitor_id"])
        return {"deleted": request.path_params["monitor_id"]}

    def ingest(request, body):
        return service.get(request.path_params["monitor_id"]).ingest(body.get("rows"))

    def labels(request, body):
        items = body.get("labels")
        if not isinstance(items, list) or not items:
            raise ServiceError("'labels' must be a non-empty list of {id, label}", 422)
        pairs = []
        for item in items:
            if not isinstance(item, dict) or "id" not in item or "label" not in item:
                raise ServiceError("Each label needs 'id' and 'label'", 422)
            pairs.append((item["id"], item["label"]))
        return service.get(request.path_params["monitor_id"]).apply_labels(pairs)

    def history(request, body):
        limit = int_param(request, "limit", 200, 1, 2000)
        return {"history": service.history(request.path_params["monitor_id"], limit)}

    def alerts(request, body):
        mid = request.path_params["monitor_id"]
        service.get(mid)
        return {"alerts": service.db.get_alerts(mid, int_param(request, "since_id", 0),
                                                int_param(request, "limit", 200, 1, 2000))}

    def performance(request, body):
        mid = request.path_params["monitor_id"]
        service.get(mid)
        return {"performance": service.db.get_performance(mid, int_param(request, "limit", 200, 1, 2000))}

    def test_alert(request, body):
        rt = service.get(request.path_params["monitor_id"])
        alert = {"monitor_id": rt.id, "monitor_name": rt.name, "id": 0, "level": "info",
                 "kind": "test", "feature": None, "message": "DriftWatch test notification",
                 "psi": None, "step": rt.monitor.step, "ts": time.time()}
        ok, detail = service.notifier.send_sync(rt.config, alert)
        return {"delivered": ok, "detail": detail}

    # ------------------------------------------------------------------ app
    async def heartbeat_loop():
        while True:
            await asyncio.sleep(heartbeat_interval)
            try:
                await run_in_threadpool(service.check_all_stale)
            except Exception:
                log.exception("heartbeat failed")

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(service.start)
        task = asyncio.create_task(heartbeat_loop())
        try:
            yield
        finally:
            task.cancel()
            await run_in_threadpool(service.stop)

    routes = [
        Route("/health", endpoint(health, public=True), methods=["GET"]),
        Route("/monitors", endpoint(create_monitor, has_body=True), methods=["POST"]),
        Route("/monitors", endpoint(list_monitors), methods=["GET"]),
        Route("/monitors/{monitor_id}", endpoint(get_monitor), methods=["GET"]),
        Route("/monitors/{monitor_id}", endpoint(delete_monitor), methods=["DELETE"]),
        Route("/monitors/{monitor_id}/ingest", endpoint(ingest, has_body=True), methods=["POST"]),
        Route("/monitors/{monitor_id}/labels", endpoint(labels, has_body=True), methods=["POST"]),
        Route("/monitors/{monitor_id}/history", endpoint(history), methods=["GET"]),
        Route("/monitors/{monitor_id}/alerts", endpoint(alerts), methods=["GET"]),
        Route("/monitors/{monitor_id}/performance", endpoint(performance), methods=["GET"]),
        Route("/monitors/{monitor_id}/test-alert", endpoint(test_alert, has_body=True), methods=["POST"]),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.service = service
    return app
