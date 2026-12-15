"""Create the Kibana data view, visualizations and dashboard for ModelGuard prediction logs.

Re-running the script updates the saved objects in place.
"""

import argparse
import json

import httpx

DATA_VIEW = "modelguard-logs"
DASHBOARD = "modelguard-logs"
PREDICTIONS = 'prediction.event: "prediction"'
REVISION = "prediction.model_version.keyword"


def save(client: httpx.Client, kind: str, object_id: str, attributes: dict, references: list) -> None:
    response = client.post(f"/api/saved_objects/{kind}/{object_id}", params={"overwrite": "true"},
                           json={"attributes": attributes, "references": references},
                           headers={"kbn-xsrf": "modelguard"})
    response.raise_for_status()


def search_source(query: str = PREDICTIONS) -> str:
    return json.dumps({"indexRefName": "kibanaSavedObjectMeta.searchSourceJSON.index",
                       "query": {"language": "kuery", "query": query}, "filter": []})


INDEX_REF = [{"name": "kibanaSavedObjectMeta.searchSourceJSON.index", "type": "index-pattern", "id": DATA_VIEW}]


def count(agg_id: str = "1", label: str = "Predictions") -> dict:
    return {"id": agg_id, "enabled": True, "type": "count", "schema": "metric", "params": {"customLabel": label}}


def metric(agg_id: str, kind: str, field: str, label: str) -> dict:
    return {"id": agg_id, "enabled": True, "type": kind, "schema": "metric",
            "params": {"field": field, "customLabel": label}}


def terms(agg_id: str, field: str, schema: str, label: str, size: int = 10) -> dict:
    return {"id": agg_id, "enabled": True, "type": "terms", "schema": schema,
            "params": {"field": field, "size": size, "order": "desc", "orderBy": "1",
                       "otherBucket": False, "missingBucket": False, "customLabel": label}}


def over_time(agg_id: str = "2") -> dict:
    return {"id": agg_id, "enabled": True, "type": "date_histogram", "schema": "segment",
            "params": {"field": "@timestamp", "useNormalizedEsInterval": True, "scaleMetricValues": False,
                       "interval": "auto", "drop_partials": False, "min_doc_count": 1, "extended_bounds": {},
                       "customLabel": "Time"}}


def line_params(value_label: str, metric_id: str = "1") -> dict:
    return {
        "type": "line",
        "grid": {"categoryLines": False},
        "categoryAxes": [{"id": "CategoryAxis-1", "type": "category", "position": "bottom", "show": True,
                          "style": {}, "scale": {"type": "linear"},
                          "labels": {"show": True, "filter": True, "truncate": 100}, "title": {}}],
        "valueAxes": [{"id": "ValueAxis-1", "name": "LeftAxis-1", "type": "value", "position": "left",
                       "show": True, "style": {}, "scale": {"type": "linear", "mode": "normal"},
                       "labels": {"show": True, "rotate": 0, "filter": False, "truncate": 100},
                       "title": {"text": value_label}}],
        "seriesParams": [{"show": True, "type": "line", "mode": "normal",
                          "data": {"label": value_label, "id": metric_id}, "valueAxis": "ValueAxis-1",
                          "drawLinesBetweenPoints": True, "lineWidth": 2, "interpolate": "linear",
                          "showCircles": True}],
        "addTooltip": True, "detailedTooltip": True, "addLegend": True, "legendPosition": "right",
        "times": [], "addTimeMarker": False, "labels": {}, "fittingFunction": "linear", "radiusRatio": 9,
        "thresholdLine": {"show": False, "value": 10, "width": 1, "style": "full", "color": "#E7664C"},
        "palette": {"type": "palette", "name": "default"},
    }


PIE_PARAMS = {"type": "pie", "addTooltip": True, "addLegend": True, "legendPosition": "right",
              "legendDisplay": "show", "isDonut": True, "distinctColors": True, "nestedLegend": False,
              "palette": {"type": "palette", "name": "default"},
              "labels": {"show": True, "values": True, "last_level": True, "truncate": 100,
                         "position": "default", "valuesFormat": "percent", "percentDecimals": 1}}

METRIC_PARAMS = {"type": "metric", "addTooltip": True, "addLegend": False,
                 "metric": {"percentageMode": False, "useRanges": False, "colorSchema": "Green to Red",
                            "metricColorMode": "None", "colorsRange": [{"from": 0, "to": 10000}],
                            "labels": {"show": True}, "invertColors": False,
                            "style": {"bgFill": "#000", "bgColor": False, "labelColor": False,
                                      "subText": "", "fontSize": 36}}}

TABLE_PARAMS = {"perPage": 10, "showPartialRows": False, "showMetricsAtAllLevels": False,
                "showTotal": False, "totalFunc": "sum", "percentageCol": ""}

# id, title, description, vis type, params, aggs, query
VISUALIZATIONS = [
    ("modelguard-summary", "Prediction summary", "All predictions in the time range", "metric", METRIC_PARAMS,
     [count(), metric("2", "cardinality", REVISION, "Model revisions serving"),
      metric("3", "avg", "prediction.fraud_probability", "Mean fraud probability")], PREDICTIONS),
    ("modelguard-decisions", "Decisions: flag vs allow", "Share of transactions flagged as fraud", "pie", PIE_PARAMS,
     [count(), terms("2", "prediction.decision.keyword", "segment", "Decision")], PREDICTIONS),
    ("modelguard-traffic-share", "Traffic share by model revision", "Which revisions are serving; two during a canary",
     "pie", PIE_PARAMS, [count(), terms("2", REVISION, "segment", "Model revision")], PREDICTIONS),
    ("modelguard-over-time", "Predictions over time by model revision",
     "Canary releases appear as a second revision taking a share of traffic", "line", line_params("Predictions"),
     [count(), over_time(), terms("3", REVISION, "group", "Model revision")], PREDICTIONS),
    ("modelguard-flagged-over-time", "Flagged transactions over time by revision", "Transactions scored as fraud",
     "line", line_params("Flagged"), [count(label="Flagged"), over_time(), terms("3", REVISION, "group", "Model revision")],
     PREDICTIONS + ' and prediction.decision: "flag"'),
    ("modelguard-amount-over-time", "Mean transaction amount over time", "Input drift: amounts jump in the drift scenario",
     "line", line_params("Mean amount"),
     [metric("1", "avg", "prediction.features.TX_AMOUNT", "Mean amount"), over_time()], PREDICTIONS),
    ("modelguard-predictions", "Predictions by model revision",
     "Each revision with its git commit, prediction count and when it served: a rolled-back canary serves only briefly",
     "table", TABLE_PARAMS,
     [count(), terms("2", REVISION, "bucket", "Model revision", 20),
      terms("3", "prediction.git_sha.keyword", "bucket", "Git commit", 1),
      metric("4", "min", "@timestamp", "First seen"), metric("5", "max", "@timestamp", "Last seen"),
      metric("6", "avg", "prediction.fraud_probability", "Mean fraud probability")], PREDICTIONS),
]

LATEST_SEARCH = "modelguard-latest-predictions"
LATEST_COLUMNS = ["prediction.model_version", "prediction.git_sha", "prediction.decision",
                  "prediction.fraud_probability", "prediction.features.TX_AMOUNT"]

# panel id -> (x, y, w, h); the grid is 48 columns wide
LAYOUT = {
    "modelguard-summary": (0, 0, 16, 9),
    "modelguard-decisions": (16, 0, 16, 9),
    "modelguard-traffic-share": (32, 0, 16, 9),
    "modelguard-over-time": (0, 9, 48, 13),
    "modelguard-flagged-over-time": (0, 22, 24, 12),
    "modelguard-amount-over-time": (24, 22, 24, 12),
    "modelguard-predictions": (0, 34, 48, 13),
    LATEST_SEARCH: (0, 47, 48, 15),
}


def dashboard_objects() -> tuple[list, list]:
    panels, references = [], []
    for index, (object_id, (x, y, w, h)) in enumerate(LAYOUT.items(), start=1):
        kind = "search" if object_id == LATEST_SEARCH else "visualization"
        panels.append({"version": "8.17.9", "type": kind, "panelIndex": str(index),
                       "panelRefName": f"panel_{index}",
                       "gridData": {"x": x, "y": y, "w": w, "h": h, "i": str(index)}, "embeddableConfig": {}})
        references.append({"name": f"panel_{index}", "type": kind, "id": object_id})
    return panels, references


def configure(base_url: str) -> None:
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=30) as client:
        existing = client.get(f"/api/data_views/data_view/{DATA_VIEW}")
        if existing.status_code == 404:
            created = client.post("/api/data_views/data_view", headers={"kbn-xsrf": "modelguard"},
                                  json={"data_view": {"id": DATA_VIEW, "name": "ModelGuard logs",
                                                      "title": "modelguard-*", "timeFieldName": "@timestamp"}})
            created.raise_for_status()
        else:
            existing.raise_for_status()

        for object_id, title, description, vis_type, params, aggs, query in VISUALIZATIONS:
            vis_state = {"title": title, "type": vis_type, "params": params, "aggs": aggs}
            save(client, "visualization", object_id,
                 {"title": title, "description": description, "visState": json.dumps(vis_state),
                  "uiStateJSON": "{}", "version": 1,
                  "kibanaSavedObjectMeta": {"searchSourceJSON": search_source(query)}}, INDEX_REF)

        save(client, "search", LATEST_SEARCH,
             {"title": "Latest predictions", "description": "Newest prediction log events",
              "columns": LATEST_COLUMNS, "sort": [["@timestamp", "desc"]],
              "kibanaSavedObjectMeta": {"searchSourceJSON": search_source()}}, INDEX_REF)

        panels, references = dashboard_objects()
        save(client, "dashboard", DASHBOARD,
             {"title": "ModelGuard prediction logs",
              "description": "Prediction logs from every API pod: traffic per model revision, decisions, drift in inputs, "
                             "and traceability to the git commit",
              "panelsJSON": json.dumps(panels), "optionsJSON": json.dumps({"useMargins": True, "hidePanelTitles": False}),
              "timeRestore": True, "timeFrom": "now-1h", "timeTo": "now",
              "refreshInterval": {"pause": False, "value": 10000},
              "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps(
                  {"query": {"language": "kuery", "query": ""}, "filter": []})}},
             references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5601")
    args = parser.parse_args()
    configure(args.url)
    print("ModelGuard Kibana data view, visualizations and dashboard are configured")


if __name__ == "__main__":
    main()
