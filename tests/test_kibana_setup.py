import json

import httpx

from app import kibana_setup


def test_dashboard_references_every_saved_object(monkeypatch):
    saved = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={})
        kind, object_id = request.url.path.split("/")[-2:]
        assert request.url.params["overwrite"] == "true"
        saved[(kind, object_id)] = json.loads(request.content)
        return httpx.Response(200, json={})

    real_client = httpx.Client
    monkeypatch.setattr(kibana_setup.httpx, "Client",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    kibana_setup.configure("http://kibana")

    dashboard = saved[("dashboard", "modelguard-logs")]
    panels = json.loads(dashboard["attributes"]["panelsJSON"])
    references = {ref["name"]: (ref["type"], ref["id"]) for ref in dashboard["references"]}
    assert len(panels) == len(kibana_setup.LAYOUT)
    for panel in panels:
        assert references[panel["panelRefName"]] in saved
    for (kind, _), body in saved.items():
        if kind == "visualization":
            state = json.loads(body["attributes"]["visState"])
            assert state["aggs"] and state["type"] in {"metric", "pie", "line", "table"}
    assert dashboard["attributes"]["timeRestore"] is True
