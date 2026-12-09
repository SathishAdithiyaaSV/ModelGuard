"""Create a local Kibana data view and prediction-by-version dashboard."""

import argparse
import json

import httpx


def create(client: httpx.Client, path: str, body: dict) -> None:
    response = client.post(path, json=body, headers={"kbn-xsrf": "modelguard"})
    if response.status_code == 409:
        return
    response.raise_for_status()


def configure(base_url: str) -> None:
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=30) as client:
        existing = client.get("/api/data_views/data_view/modelguard-logs")
        if existing.status_code == 404:
            create(client, "/api/data_views/data_view", {"data_view": {"id": "modelguard-logs", "name": "ModelGuard logs", "title": "modelguard-*", "timeFieldName": "@timestamp"}})
        else:
            existing.raise_for_status()
        vis = {
            "title": "Predictions by model revision", "type": "table",
            "params": {"perPage": 10, "showPartialRows": False, "showMetricsAtAllLevels": False,
                       "showTotal": False, "totalFunc": "sum"},
            "aggs": [{"id": "1", "enabled": True, "type": "count", "schema": "metric", "params": {}},
                     {"id": "2", "enabled": True, "type": "terms", "schema": "bucket",
                      "params": {"field": "prediction.model_version.keyword", "size": 20, "order": "desc", "orderBy": "1"}}],
        }
        search = {"indexRefName": "kibanaSavedObjectMeta.searchSourceJSON.index", "query": {"language": "kuery", "query": 'prediction.event: "prediction"'}, "filter": []}
        create(client, "/api/saved_objects/visualization/modelguard-predictions", {
            "attributes": {"title": "Predictions by model revision", "visState": json.dumps(vis),
                           "uiStateJSON": "{}", "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps(search)}},
            "references": [{"name": "kibanaSavedObjectMeta.searchSourceJSON.index", "type": "index-pattern", "id": "modelguard-logs"}],
        })
        panels = [{"version": "8.17.9", "type": "visualization", "panelIndex": "1", "panelRefName": "panel_1",
                   "gridData": {"x": 0, "y": 0, "w": 24, "h": 12, "i": "1"}, "embeddableConfig": {}}]
        create(client, "/api/saved_objects/dashboard/modelguard-logs", {
            "attributes": {"title": "ModelGuard prediction logs", "description": "Prediction counts by deployed revision",
                           "panelsJSON": json.dumps(panels), "optionsJSON": "{}", "timeRestore": False,
                           "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps({"query": {"language": "kuery", "query": ""}, "filter": []})}},
            "references": [{"name": "panel_1", "type": "visualization", "id": "modelguard-predictions"}],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5601")
    args = parser.parse_args()
    configure(args.url)
    print("ModelGuard Kibana data view and dashboard are configured")


if __name__ == "__main__":
    main()
