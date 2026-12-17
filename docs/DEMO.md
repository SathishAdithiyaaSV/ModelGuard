# ModelGuard live demo script (about 8 minutes)

Run from the repository root with the project virtual environment active and
`MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. Each step lists what to say, what to
run and what the audience should see. Record a backup screen capture of a full
rehearsal: Jenkins, Docker Hub and the canary each take a few minutes.

## Before the audience arrives (10 minutes)

```bash
sudo systemctl start jenkins
MODELGUARD_METRICS_BIND=192.168.58.1 docker compose --profile metrics up -d
minikube start -p modelguard            # node must have 7 GiB (see README, Resource budget)
python -m app.scenario normal            # generator back to ordinary traffic
python -m app.scenario status            # rollout Healthy, HPA at 10, analysis runs listed
```

To run steps 3–5 from the frontend instead of a terminal, start the demo runner
in its own terminal and keep it visible. The frontend's *Release scenarios*
section then runs each scenario on click and shows the exact command, every
kubectl command and the live Jenkins, Argo, judge and drift-check output:

```bash
python -m app.demo_runner                # http://127.0.0.1:8765
```

From the console, the drift button shifts amounts ×4 (the retraining cap), so
one retrain closes the gap and the next drift check comes back stable.

Open these in browser tabs, each from its own terminal:

| Tab | Command | URL |
| --- | --- | --- |
| API and frontend | `while true; do kubectl --context modelguard -n modelguard port-forward svc/modelguard 8000:80; sleep 1; done` | http://127.0.0.1:8000/ (scenario buttons) |
| Frontend for showing releases | none (NodePort) | http://192.168.58.2:30080/ — refreshing never fails while pods are replaced |
| Grafana | `kubectl --context modelguard -n modelguard port-forward svc/modelguard-grafana 3000:3000` | http://127.0.0.1:3000/ (dashboards *ModelGuard serving* and *ModelGuard delivery*) |
| Prometheus alerts | `kubectl --context modelguard -n modelguard port-forward svc/modelguard-prometheus 9090:9090` | http://127.0.0.1:9090/alerts |
| Kibana | `kubectl --context modelguard -n modelguard port-forward svc/modelguard-kibana 5601:5601` | http://127.0.0.1:5601/ (dashboard *ModelGuard prediction logs*) |
| Jenkins | (system service) | http://localhost:8080/job/ModelGuard/ |
| Argo | `kubectl argo rollouts get rollout modelguard -n modelguard --context modelguard --watch` (plugin optional) | terminal |

A port-forward stays bound to one pod and stops when a release replaces it; the
loop on the API tab reconnects, so refresh the page after a promotion.

Check that no alert is firing except possibly `ModelGuardCanaryRolledBack` from
a rehearsal. The drift job checks every two minutes and has no cooldown; it only
waits while another Jenkins build is queued or running.

## 1. Baseline (1 minute)

* The generator sends about 5 transactions per second; *ModelGuard serving*
  shows requests, p95 latency and flag rate by revision, all from one stable revision.
* Kibana shows predictions grouped by model revision; every log line carries the
  revision and git SHA.
* Score one transaction in the frontend.

## 2. Good release (2–3 minutes; start it first)

```bash
# Make a visible change, for example a frontend wording change in app/static/index.html
git commit -am "Demo: update frontend wording" && git push origin main
```

* Jenkins starts within seconds (GitHub webhook): tests, training, offline
  gate, MLflow registration, image push to Docker Hub, Ansible deploy.
* Argo goes to 10%, the judge Job compares canary and stable on the same live
  requests, then 50%, then 100%. Grafana shows the second revision appear and
  take over the traffic; the frontend shows the change after a refresh, with no
  failed requests in the generator log.

## 3. Bad release (2 minutes)

```bash
python -m app.scenario bad
```

* The generator starts sending 30% new patterns (unseen channel `WALLET`,
  missing shipping coordinates); the stable model scores them as missing values.
* The queued candidate passed the offline gate (show its AUC in MLflow), but at
  10% the judge sees about 14–20% server errors from it and fails.
* Argo aborts, all traffic returns to stable, `ModelGuardCanaryRolledBack` fires.
  The Jenkins console prints the rollback reason and blast radius (about 20–30
  canary predictions instead of every request).

```bash
python -m app.scenario normal
```

## 4. Drift (2 minutes, plus up to 2 minutes for the next scheduled check)

```bash
python -m app.scenario drift
```

* Transaction amounts shift eightfold. At the next two-minute check the drift
  job finds KS ≈ 0.6 on amounts; `ModelGuardDriftDetected` fires and Jenkins is
  queued with an amount-adaptation parameter.
* The retrained model goes through exactly the same canary gate and is promoted.

```bash
python -m app.scenario normal
```

## 5. Load spike (2 minutes)

```bash
python -m app.loadtest spike --spike-workers 24 --spike-duration 180 --no-mlflow
```

* The HPA target rises within about two minutes and new pods join the
  *Serving pods by revision* panel. Do not exceed 24 workers on the demo laptop.

## Closing (30 seconds)

Show *ModelGuard delivery*: deployment frequency, lead time, change failure
ratio, time to restore, releases stopped by each gate, blast radius, drift to
new model, capacity and traceability, all measured from the runs above.

## If something goes wrong

* **Analysis waits forever:** the generator is not running (`ModelGuardNoTraffic`).
  `kubectl --context modelguard -n modelguard rollout restart deployment/modelguard-traffic`.
* **Vault sealed after a restart:** the `ModelGuardVault` Jenkins job unseals it
  within five minutes, or run it manually.
* **API server stops responding:** the node is out of memory; stop load Jobs and
  give Minikube 7 GiB (README, Resource budget).
* **Switch to the recorded backup** if Jenkins or Docker Hub is slow.
