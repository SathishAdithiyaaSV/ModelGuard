# Safe Model Releases: an MLOps Delivery Platform

CSE 816 Software Production Engineering capstone, domain: MLOps.
Repository: ModelGuard. Measurements taken on 9–11 December 2026 on the local
installation (Jenkins builds 5–23).

## 1. Problem and scope

We deliver a fraud-scoring web service and, more importantly, the system that
releases it safely. A payment system (simulated by a traffic generator) sends
one transaction; the service returns a fraud probability and a flag/allow
decision. The model is a small XGBoost classifier trained on labeled synthetic
transactions from SynCCFD. Every model update, from a code change or from
automatic retraining on drifted data, is treated as a software release: tested,
trained, gated offline, packaged, exposed to a small share of live traffic
(canary), and then promoted or rolled back automatically.

All data is synthetic. The results show that the delivery system behaves as
designed; they are not evidence of fraud-detection performance on real payments.

## 2. Architecture

```
 git push ──► Jenkins ──► tests ─► train ─► offline gate ─► MLflow registry
   ▲            ▲                               │ (reject: exit 3, nothing published)
   │            │                               ▼
   │            │        Docker image (model + git SHA) ─► Docker Hub
   │            │                               │
   │            │                               ▼
   │    drift job (CronJob,          Ansible deploy.yml ─► Argo Rollouts canary
   │    Vault-authenticated)                    10% ─► judge ─► 50% ─► judge ─► 100%
   │            ▲                               │ fail: automatic rollback
   │            │                               ▼
   │     shared request store ◄──── FastAPI pods (HPA 10–16) ◄── traffic generator
   │                                           │
   └── Prometheus + Grafana (metrics, alerts) ◄─┤──► Fluent Bit ─► Logstash ─► Elasticsearch ─► Kibana
       delivery-metrics exporter ◄── MLflow (release records, capacity runs)
```

| Concern | Tool | Why |
| --- | --- | --- |
| Source control | Git, GitHub | Branches and pull requests; Jenkins tracks `main`. |
| CI/CD | Jenkins (declarative pipeline) | Named in the guidelines; runs tests, training, gate, image build/push and deployment in one auditable pipeline with parameters for scenarios. |
| Experiment tracking, registry | MLflow | Records every training run, its parameters, metrics and artifacts, and registers `modelguard-fraud` versions; also stores release outcomes and capacity runs. |
| Packaging | Docker, Docker Hub | Immutable release image `imt2023030/modelguard:<sha>-<build>` with the model and git SHA baked in. |
| Local stacks | Docker Compose | MLflow and the delivery-metrics exporter outside the cluster, as planned for a 16 GB laptop. |
| Orchestration | Kubernetes (Minikube) | Rollout, Services, HPA, CronJob, Jobs, PVCs on a single node. |
| Progressive delivery | Argo Rollouts | Canary steps with analysis Jobs and automatic abort. |
| Configuration management | Ansible roles | `cluster`, `argo_rollouts`, `modelguard`, `monitoring`, `logging`, `vault` (site.yml), `jenkins` (platform.yml), and `deploy.yml` for releases. |
| Metrics and alerts | Prometheus, Grafana | Scrapes API pods by revision, Argo and the delivery exporter; alert rules; two provisioned dashboards. |
| Logs | Fluent Bit, Logstash, Elasticsearch, Kibana | Every prediction is a JSON log event with model revision and git SHA; Kibana dashboard of predictions by revision. |
| Secrets | HashiCorp Vault | The drift job authenticates with its Kubernetes service account and may read only the Jenkins trigger credential. |
| Autoscaling | Kubernetes HPA | CPU-based, 10–16 replicas of the Rollout. |

## 3. How a release is judged

**Offline gate (before release).** Training rejects a candidate when the held-out
set has fewer than 5 frauds, ROC AUC < 0.80 or average precision < 0.05. A
rejected candidate exits with status 3; Jenkins records it as stopped by the
offline gate and publishes nothing.

**Canary judge (our own code, `app/judge.py`).** Fraud labels arrive days later,
so the judge compares behaviour, not accuracy. At 10% and 50% the analysis Job
waits for at least 30 new live requests, replays exactly those requests to the
stable and canary Services, and checks:

| Check | Fails if (effect size **and** paired test) | Catches |
| --- | --- | --- |
| Error rate | canary error rate ≥ 2 points above stable **and** exact McNemar p < 0.05 (one-sided); immediately above 25% | crashes, bad-input handling |
| Latency | canary median ≥ 1.5 × stable and ≥ 5 ms slower **and** Wilcoxon signed-rank p < 0.01 (one-sided) | models too heavy for real load |
| Flag rate | flagged share differs by > 15 points **and** exact McNemar p < 0.05 (two-sided) | flagging far too much or too little |
| Score distribution | two-sample KS on scores rounded to 0.01, p < 0.01 | wild changes in behaviour |
| Minimum requests | fewer than 30 successful pairs: keep collecting | decisions from tiny samples |

Every request is answered by both revisions, so the error, latency and flag
checks use *paired* tests. McNemar's test looks only at the requests on which
the two revisions disagree (one failed, the other did not): if they were equally
good each disagreement would go either way with probability ½, so the exact
binomial probability of the observed split is the p-value. A request both
revisions fail is bad input and is not counted against the canary. The
Wilcoxon signed-rank test ranks per-request latency differences, so one slow
outlier cannot decide the result, as it can for a p95 over 30 requests. A
check fails only when the difference is large enough to matter *and*
significant, the same rule the drift check uses: with many requests, trivial
differences become significant. A large difference that is not yet significant
is inconclusive and the judge keeps collecting requests, bounded by the
analysis deadline. An earlier version used fixed limits (canary errors ≤ 5%,
p95 ≤ 2 × stable, flag rate within 15 points); the measurements in sections
5–7 were taken with it.

**Validation of the statistical judge (13 December 2026).** On a fresh local
installation, seven candidates went through `deploy.yml` and `release_wait`
exactly as in the pipeline; every verdict is in `docs/judge-validation.json`:

| Candidate | Traffic | Outcome | Judge evidence |
| --- | --- | --- | --- |
| Standard model, three times | normal | promoted 3 of 3 (154 s each) | latency p 0.26–0.96, no errors, KS p ≥ 0.82 |
| Amount-adapted model (×4) | amounts ×4 | promoted | latency p 0.08 and 0.95, KS p 0.49 and 0.66 |
| Brittle model, three times | 30% unseen patterns | rolled back at 10%, 3 of 3 | canary errors 20%, 18%, 16% vs stable 0%; McNemar p 0.001, 0.002, 0.004 |

Each brittle candidate was detected 51 s after deployment and restored at 61 s;
it served 26/283, 24/280 and 24/306 predictions (8–9%). Its error rate was
below the 25% ceiling every time, so the McNemar test, not the ceiling, made
the decision. The latency failure and the inconclusive path are covered by
unit tests only.

Rounding to 0.01 was added after measurement: most scores are near zero and KS
is rank-based, so a retrained model that moves every score from 0.001 to 0.002
looked like a complete change (p = 0.016 on 30 requests, next to the 0.01 limit).
In a replay of 72 windows, good candidates passed in all of them and the brittle
candidate failed in all windows of 69 or more requests.

**Limit stated openly.** The judge detects a model that misbehaves or differs
sharply, not one that is slightly less accurate. Canary weights are approximated
by pod counts (no service mesh), and there is no separate comparison at 100%.

## 4. Drift and the closed loop

Every two minutes a CronJob compares the latest 1,000 live requests (last hour)
with the training baseline on amount, channel and two geographic distances. A
feature drifts if its Bonferroni-adjusted KS p-value is below 0.01 and the
statistic is at least 0.15. The result is stored for Prometheus
(`modelguard_drift_detected` → alert `ModelGuardDriftDetected`). On drift the job
authenticates to Vault, reads the Jenkins credential and queues the same
pipeline with an amount-adaptation parameter (median shift, capped at ×4). It
queues nothing while a ModelGuard build is already queued or running, so the
same drift is not retrained twice; there is no time-based cooldown. The retrained model goes through
the same offline gate and canary. Nothing skips the gate.

## 5. Scenarios

| Scenario | Command | Expected | Observed |
| --- | --- | --- | --- |
| Good release | `git push` | promoted | builds 13, 16, 18, 19 promoted |
| Bad release | `python -m app.scenario bad` | rolled back at 10% | builds 14, 21, 22 rolled back by the judge (canary error rate 18%, 20%, 14%) |
| Offline-gate failure | `python -m app.scenario offline` | stopped before release | builds 17, 23 stopped (AUC 0.28) |
| Drift | `python -m app.scenario drift` | alert, retrain, gated release | build 20: KS 0.60, alert fired, promoted |
| Load spike | `python -m app.loadtest spike` | HPA adds pods | 12 → 16 desired replicas |

The bad candidate is trained without missing-value examples: it rejects the new
channel `WALLET` and fills missing shipping coordinates with zero, yet it passes
the offline gate (AUC 0.990) because historical test data has no such inputs.
The production model learns how to score missing values from 5% of training
rows without shipping distance and 2% with an unknown channel (AUC 0.983).

## 6. Measured operations metrics

All values were measured from the runs listed in the appendix and are exported
by `app.delivery_metrics` to the *ModelGuard delivery* dashboard.

| Group | Metric | Value | Basis |
| --- | --- | --- | --- |
| DORA | Deployment frequency | 8 promotions in the 30-day window (0.27/day) | builds 10–20 |
| DORA | Lead time, commit to 100% live | median 323 s (224–381 s) | 5 push releases: 11, 13, 16, 18, 19 |
| DORA | Change failure rate | 43% (6 of 14 deployed releases) | includes 3 intentionally bad releases and 2 no-traffic timeouts |
| DORA | Time to restore | 62–72 s for the three bad-release runs; median 159 s over all 6 rollbacks | builds 6, 9, 12, 14, 21, 22 |
| Release safety | Time to detect a bad canary | 61–62 s for the bad-release runs; median 62 s including build 9 (225 s) | judge verdicts only |
| Release safety | Blast radius | 23/355, 17/334, 31/304 predictions (6.5%, 5.1%, 10.2%; mean 7.3%) vs 100% for a full rollout | builds 14, 21, 22 |
| Release safety | Candidates stopped | offline gate 2, canary judge 4 (3 bad-release runs + build 9) | |
| Adaptation | Drift detected → new model live | 214–231 s (median 216 s) | builds 10, 15, 20 |
| Adaptation | Retraining duration | 8–17 s (mean 10.5 s) | all training runs |
| Serving | p95 latency at 5 requests/s | 30–70 ms | generator logs |
| Serving | Max requests/s per pod | 151 and 154 (p95 147–149 ms, 0 errors) | two 60-second saturation runs |
| Serving | HPA scale-out | target raised after 113 s; new pods serving after 233 s | one spike, 24 workers |
| Serving | Traceability | 100% (49,203 of 49,203 predictions in 24 h) | Elasticsearch |

Notes on these numbers:

* Two earlier rollbacks (builds 6 and 12) were analysis timeouts: no live traffic
  reached the judge (Job condition `DeadlineExceeded`). They count as failed
  changes but not as detections. Build 12's 13.8-hour "restore" includes time
  the machine was suspended; it is kept in the data, which is why medians are
  reported alongside means.
  The continuous generator and the `ModelGuardNoTraffic` alert fix this.
* Build 15 was queued by a **false** drift alarm: the generator simulated a
  smaller population than training, which shifted terminal distances to KS 0.10.
  After aligning the population and raising the effect-size threshold, normal
  traffic measured KS 0.05–0.07 and a ×8 amount shift 0.60.
* The spike throughput (83 requests/s from one load client) is below a single
  pod's capacity, so the load client and CPU contention during pod start-up, not
  the API, limited it; 57 of about 20,000 requests failed during scale-out.
* Lead time for builds before the GitHub webhook was added includes up to two
  minutes of SCM polling; later builds start within seconds of the push.

## 7. Incidents found during measurement

1. **Releases rolled back without traffic.** Builds 6 and 12 waited 30 minutes for
   requests, then failed. Fix: an always-on in-cluster traffic generator,
   a no-traffic alert, and rollback reasons recorded per release.
2. **Over-sensitive score test.** See section 3; fixed by comparing scores at 0.01 resolution.
3. **False drift alarm.** See section 6.
4. **Node memory exhaustion.** A load test on the 6 GiB Minikube node made the API
   server unresponsive (5.94 GiB resident, 17.5 million limit hits). Fix: 7 GiB
   node, HPA maximum 16, memory-limited load Jobs, a smaller generator dataset.
5. **Re-applying the bootstrap playbook started an unintended canary** of the
   placeholder image; it was reverted before any analysis ran. Fix: the
   `modelguard` role keeps the live images of release-owned resources.

## 8. Requirement mapping

| Requirement | Where |
| --- | --- |
| Version control and collaboration | GitHub repository, feature branches and pull requests |
| CI/CD | `Jenkinsfile`: fetch, build, tests, train and gate, register, image, push, deploy, wait for canary, record metrics |
| Containers and Kubernetes | `Dockerfile`, `Dockerfile.release`, `compose.yaml`, `infrastructure/k8s/` |
| Configuration management | `infrastructure/ansible/` roles and playbooks |
| Monitoring and logging | `infrastructure/k8s/monitoring.yaml`, `grafana.yaml`, `logging.yaml`, `app/kibana_setup.py` |
| Cutting-edge extension | Argo Rollouts canary (`rollout.yaml`, `analysis.yaml`) and MLflow registry |
| Advanced features | Vault (`vault.yaml`, `app/drift_trigger.py`), Ansible roles, HPA (`hpa.yaml`) |
| Innovation | Label-free judge (`app/judge.py`) and drift-to-retrain loop through the same gate |
| Domain-specific | Training, registry, serving, drift monitoring and automated retraining |

## 9. Limitations and future work

* GitHub reaches the local Jenkins through an ngrok tunnel restricted to
  `POST /github-webhook/`; a free ngrok URL can change on restart, which needs
  the webhook URL updated in GitHub. A hosted Jenkins would remove the tunnel.
* Manifests are applied with Ansible and `kubectl`; a Helm chart was planned but not adopted.
* Real fraud labels and accuracy-based gates, time-based evaluation splits, and
  drift adaptations other than amount scaling are out of scope.
* The SQLite request store and single-node volume do not scale to multiple nodes.
* Elasticsearch security, Vault TLS and backups are disabled for the local demo.

## 10. Team contributions

Planned ownership from the proposal: A — model, training, serving API, tests,
traffic generator and scenarios; B — cluster and Ansible roles, Jenkins, Docker
Hub, Vault, ELK; C — Argo Rollouts, canary judge, drift job, delivery metrics,
Grafana dashboards. *Each member should describe their actual contributions and
reviewed pull requests here before submission.*

## Appendix: release log

Durations in seconds; "canary / window" is the blast radius.

| Build | Commit | Variant | Outcome | Stopped by | Reason | Lead | Rollout | Detect | Restore | Drift → live | Canary / window | Train |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | a6adbeb | standard | failed before deploy | | empty parameter | | | | | | | |
| 6 | 50685f5 | standard | rolled back | | analysis timeout | 3193 | 1950 | 1936 | 1946 | | | 14 |
| 7, 8 | b5a7c32 | standard | failed before deploy | | | | | | | | | 10, 9 |
| 9 | b5a7c32 | standard | rolled back | canary | judge (KS) | | 250 | 225 | 245 | | | 17 |
| 10 | b5a7c32 | standard ×4.0 | promoted | | | | 167 | | | 231 | | 14 |
| 11 | 4488b85 | standard | promoted | | | 381 | 168 | | | | | 13 |
| 12 | 4fe500e | standard | rolled back | | analysis timeout | | 49654 | 49650 | 49650 | | | 13 |
| 13 | ecfff01 | standard | promoted | | | 274 | 165 | | | | | 9 |
| 14 | ecfff01 | brittle | rolled back | canary | judge (errors 18%) | | 76 | 61 | 72 | | 23 / 355 | 9 |
| 15 | ecfff01 | standard | promoted | | false drift alarm | | 167 | | | 214 | | 9 |
| 16 | cab3bd6 | standard | promoted | | | 331 | 165 | | | | | 10 |
| 17 | cab3bd6 | degraded | stopped | offline gate | AUC 0.28 | | | | | | | 4 |
| 18 | 13f3dd0 | standard | promoted | | | 224 | 165 | | | | | 8 |
| 19 | 68e92b6 | standard | promoted | | | 323 | 165 | | | | | 9 |
| 20 | 68e92b6 | standard ×4.0 | promoted | | drift (KS 0.60) | | 165 | | | 216 | | 10 |
| 21 | 68e92b6 | brittle | rolled back | canary | judge (errors 20%) | | 76 | 62 | 72 | | 17 / 334 | 10 |
| 22 | 68e92b6 | brittle | rolled back | canary | judge (errors 14%) | | 65 | 62 | 62 | | 31 / 304 | 9 |
| 23 | 68e92b6 | degraded | stopped | offline gate | | | | | | | | 5 |
