# Deploying Swaparoony to OpenShift

This guide covers deploying the Swaparoony face-swap API to an OpenShift cluster
using **KServe in RawDeployment mode** (via OpenShift AI). It is written against
the `kcd-sf.sandbox5475.opentlc.com` cluster but applies to any OpenShift cluster
that meets the prerequisites below.

There is no scale-to-zero: the model holds InsightFace/ONNX models in GPU memory
and runs as a single always-on replica pinned to a GPU node.

---

## 1. What gets deployed

| Item | Value |
|------|-------|
| Deployment mode | KServe `RawDeployment` (no Knative/Serverless required) |
| Namespace / project | `kcd-face-swapper` |
| InferenceService | `swaparoony-face-swap` |
| Container image | `ghcr.io/thesteve0/kcd-swaparoony-kserve:0.2.10` (public, GPU/CUDA) |
| Container port | `8080` |
| GPU | 1 × `nvidia.com/gpu` (NVIDIA L40S on this cluster) |
| Model endpoint | `/v1/models/swaparoony-face-swap` |
| Predict endpoint | `POST /v1/models/swaparoony-face-swap:predict` |
| Shim service | `swaparoony-predictor` (ClusterIP, port 80 → 8080) |
| Public exposure | **None** — the predictor is internal-only (no Route) |

The manifest lives at [`deploy/openshift-deploy.yaml`](deploy/openshift-deploy.yaml) and
contains **two** objects: the `InferenceService` and a small ClusterIP "shim"
Service (`swaparoony-predictor`). See section 6 for why the shim exists — it is
what the frontend discovers, and it deliberately keeps the predictor private.

---

## 2. Prerequisites

### 2.1 Tools and access

- `oc` CLI installed and logged in with **cluster-admin** (or at least a user who
  can create projects and `InferenceService` objects).
- On the `kcd-sf` cluster the kubeconfig is at
  `install/kcd-sf.sandbox5475.opentlc.com/auth/kubeconfig` in the
  `openshift-setup` repo:

  ```bash
  export KUBECONFIG=/path/to/openshift-setup/install/kcd-sf.sandbox5475.opentlc.com/auth/kubeconfig
  oc whoami            # -> system:admin
  oc whoami --show-server
  ```

### 2.2 Cluster must have these operators / components

KServe `InferenceService` support comes from **OpenShift AI (RHOAI)** with the
KServe component set to `Managed` and RawDeployment as the default serving mode.
The GPU stack (NVIDIA GPU Operator + Node Feature Discovery) must also be present.

Verify everything is ready **before** deploying:

```bash
# OpenShift AI / KServe CRD must exist
oc get crd inferenceservices.serving.kserve.io

# DataScienceCluster must have kserve Managed
oc get datasciencecluster -o jsonpath='{.items[0].spec.components.kserve.managementState}{"\n"}'

# At least one GPU node must be Ready
oc get nodes -l nvidia.com/gpu.present=true

# The GPU node should advertise allocatable nvidia.com/gpu
oc get nodes -l nvidia.com/gpu.present=true \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}'
```

Expected: the CRD exists, `kserve` reports `Managed`, and you see a GPU node with
`nvidia.com/gpu` >= 1.

> **Note for the current `kcd-sf` cluster:** OpenShift AI (with KServe) and the
> GPU stack (NVIDIA L40S node + GPU operator) are installed and the deployment
> described here has been verified end-to-end. One important cluster-specific
> detail: OpenShift AI is configured with `rawDeploymentServiceConfig: Headless`,
> so the KServe-managed predictor service is headless. That is exactly why the
> manifest ships the `swaparoony-predictor` ClusterIP shim — see section 6.

---

## 3. (Optional) Build and push your own image

The manifest uses the prebuilt, public image
`ghcr.io/thesteve0/kcd-swaparoony-kserve:0.2.10`, so you can **skip this section**
and go straight to section 4.

Build only if you changed the code, models, or destination images. Use the
CUDA/GPU Dockerfile (matches the deployed image):

```bash
cd /path/to/swaparoony

# inswapper_128.onnx must be present under models/ (Git LFS + manual download)
git lfs pull

# Build (GPU/CUDA base image)
podman build -f Dockerfile.cuda.kserve -t ghcr.io/<you>/kcd-swaparoony-kserve:<tag> .

# Push to a registry the cluster can pull from
podman push ghcr.io/<you>/kcd-swaparoony-kserve:<tag>
```

Then update the `image:` field in `deploy/openshift-deploy.yaml`. If the registry
is private, create a pull secret and link it to the namespace's default service
account:

```bash
oc create secret docker-registry ghcr-pull \
  --docker-server=ghcr.io --docker-username=<user> --docker-password=<token> \
  -n kcd-face-swapper
oc secrets link default ghcr-pull --for=pull -n kcd-face-swapper
```

---

## 4. Deploy

### 4.1 Create the project

```bash
oc new-project kcd-face-swapper
# or, if it should be dashboard-visible in OpenShift AI:
#   oc create ns kcd-face-swapper
#   oc label ns kcd-face-swapper opendatahub.io/dashboard=true
```

### 4.2 Apply the InferenceService

```bash
oc apply -f deploy/openshift-deploy.yaml
```

Key details already set in the manifest:

- `serving.kserve.io/deploymentMode: RawDeployment` — no Serverless/Knative needed.
- `serving.kserve.io/disable-initializer: "true"` — the model is baked into the
  image; KServe's storage-initializer is skipped.
- `serving.kserve.io/stop: "false"` — set to `"true"` later to shut the service
  down and release the GPU (see section 7).
- A toleration for `nvidia.com/gpu` (`operator: Exists`), which tolerates this
  cluster's `nvidia.com/gpu=l40s:NoSchedule` taint. The `nvidia.com/gpu: 1`
  resource request forces the pod onto the GPU node.
- Env vars redirect writable caches (`HOME`, `MPLCONFIGDIR`, `INSIGHTFACE_HOME`)
  to writable paths, required under OpenShift's restricted SCC.

---

## 5. Verify the deployment

Model load pulls the image and initializes InsightFace on the GPU — first start
can take a few minutes.

```bash
# InferenceService status (wait for READY = True)
oc get inferenceservice swaparoony-face-swap -n kcd-face-swapper

# Underlying pod
oc get pods -n kcd-face-swapper -l serving.kserve.io/inferenceservice=swaparoony-face-swap

# Follow startup logs — look for "Model loaded successfully, starting server..."
oc logs -f -n kcd-face-swapper \
  -l serving.kserve.io/inferenceservice=swaparoony-face-swap

# Wait until Ready
oc wait --for=condition=ready --timeout=600s \
  inferenceservice/swaparoony-face-swap -n kcd-face-swapper
```

Confirm the model is actually using the GPU — the logs from the first `predict`
call print the ONNX execution providers; you should see
`CUDAExecutionProvider` (not just `CPUExecutionProvider`) and the GPU name/memory.

---

## 6. Service discovery and testing (predictor stays private)

The predictor is **never exposed publicly** — there is no Route. Two Services
sit in front of the predictor pods:

| Service | Type | ClusterIP | Purpose |
|---------|------|-----------|---------|
| `swaparoony-face-swap-predictor` | Headless | `None` | Created automatically by KServe. **Do not rely on it for env-var discovery** (headless services get no `<SVC>_SERVICE_HOST` injection and the ingress router can't back them). |
| `swaparoony-predictor` | ClusterIP | e.g. `172.30.128.66` | The shim in `deploy/openshift-deploy.yaml`. This is what the frontend uses. |

### 6.1 Why the shim service exists (the headless problem)

On this cluster OpenShift AI is configured with
`rawDeploymentServiceConfig: Headless`, so the KServe-managed
`swaparoony-face-swap-predictor` Service is created with `clusterIP: None`.
Two consequences:

- Kubernetes does **not** inject `SWAPAROONY_FACE_SWAP_PREDICTOR_SERVICE_HOST`
  env vars into other pods for a headless service, so the frontend's nginx (which
  discovers the backend purely from injected service env vars) has nothing to
  proxy to.
- An OpenShift Route pointed at a headless service returns
  `503 Application is not available` because the router has no backends.

The fix is the `swaparoony-predictor` **ClusterIP** Service shipped in the
manifest. It selects the same predictor pods
(`app: isvc.swaparoony-face-swap-predictor`) and, being a normal ClusterIP
service, causes Kubernetes to auto-inject into every pod in the namespace:

```
SWAPAROONY_PREDICTOR_SERVICE_HOST=<clusterIP>
SWAPAROONY_PREDICTOR_SERVICE_PORT=80
```

The frontend's `nginx.conf.template` references exactly those two variables, so
the frontend discovers the predictor with **zero manual configuration** and the
predictor is still only reachable inside the cluster. (Service name →
env-var prefix mapping: `swaparoony-predictor` → `SWAPAROONY_PREDICTOR`.)

> Env vars are injected only for services that already exist when a pod starts.
> If you deploy the frontend *before* this manifest, restart the frontend pods
> (`oc rollout restart deploy/<frontend>`) so they pick up the injected vars.

### 6.2 Quick internal test (port-forward)

Because the predictor is private, test it from your workstation with
`oc port-forward` against the **shim** ClusterIP service:

```bash
oc port-forward -n kcd-face-swapper svc/swaparoony-predictor 8080:80 &

# Health / model-ready
curl http://localhost:8080/v1/models/swaparoony-face-swap
```

### 6.3 Send a real face-swap request (through the port-forward)

The API takes a base64-encoded image plus 1-based face indices and returns a
base64 image per destination portrait.

```bash
IMG=$(base64 -w0 headshot.webp)
curl -s -X POST "http://localhost:8080/v1/models/swaparoony-face-swap:predict" \
  -H "Content-Type: application/json" \
  -d "{\"image\":\"$IMG\",\"source_face_id\":1,\"destination_face_id\":1}" \
  | python -c "import sys,json;d=json.load(sys.stdin);print(d['success'],d.get('message'),len(d.get('swapped_images',[])))"
```

A successful response has `success: true` and one entry in `swapped_images` per
destination portrait (there are 7 configured in `src/swaparoony/core/config.py`).
In production the same request is issued by the frontend's nginx, which proxies
`/api/predict` to `http://$SWAPAROONY_PREDICTOR_SERVICE_HOST:$SWAPAROONY_PREDICTOR_SERVICE_PORT/v1/models/swaparoony-face-swap:predict`.

---

## 7. Managing the service (start / stop the GPU)

The GPU is the expensive resource. To shut the model down and free the GPU
without deleting the manifest, flip the `stop` annotation:

```bash
# Stop (deletes the pod, releases the GPU)
oc annotate inferenceservice swaparoony-face-swap -n kcd-face-swapper \
  serving.kserve.io/stop="true" --overwrite

# Start again
oc annotate inferenceservice swaparoony-face-swap -n kcd-face-swapper \
  serving.kserve.io/stop="false" --overwrite
```

You can also do this from the OpenShift web console:
*Home → API Explorer → filter "inferenceservice" → Instances → edit the
`serving.kserve.io/stop` annotation.*

---

## 8. Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `the server doesn't have a resource type "inferenceservice"` | OpenShift AI/KServe not installed. See section 2.2. |
| Pod `Pending`, event `0/N nodes … didn't match … taint` or `Insufficient nvidia.com/gpu` | No schedulable GPU node. Check `oc get nodes -l nvidia.com/gpu.present=true` and that the GPU operator is `Succeeded`. |
| `ServerlessModeRejected` | The manifest sets `deploymentMode: RawDeployment`; confirm the annotation wasn't stripped. |
| `storage-initializer` init container fails ("Cannot recognize storage type") | Confirm `serving.kserve.io/disable-initializer: "true"` is present — the model is baked into the image. |
| Model `not ready` / readiness probe failing | Check `oc logs …` for `Model loaded successfully`. First load is slow; the probe `initialDelaySeconds` is 60s. |
| Logs show only `CPUExecutionProvider` | GPU not visible to the container. Verify the GPU request/limit and that the GPU operator's device plugin is running. |
| `ErrImagePull` / `ImagePullBackOff` | Private registry — create and link a pull secret (section 3). |
| Frontend gets no upstream / nginx errors "host not found" | The `SWAPAROONY_PREDICTOR_SERVICE_*` env vars weren't injected. Confirm the `swaparoony-predictor` ClusterIP service exists (`oc get svc -n kcd-face-swapper`) and that it was created **before** the frontend pod started; if not, `oc rollout restart` the frontend. Do **not** rely on the headless `swaparoony-face-swap-predictor` service — see section 6.1. |
| `curl` to the shim returns nothing / connection refused | The shim's endpoints are empty. Check `oc get endpoints swaparoony-predictor -n kcd-face-swapper` — the selector `app: isvc.swaparoony-face-swap-predictor` must match a running predictor pod. |
| (If you add a Route) Route returns 503 | A Route pointed at the **headless** service has no backends. Point the Route at the `swaparoony-predictor` ClusterIP service instead — but note this project intentionally keeps the predictor private (no Route). |

Handy log/collection commands:

```bash
oc describe inferenceservice swaparoony-face-swap -n kcd-face-swapper
oc describe pod -n kcd-face-swapper -l serving.kserve.io/inferenceservice=swaparoony-face-swap
oc get events -n kcd-face-swapper --sort-by=.lastTimestamp | tail -30
```

---

## 9. Cleanup

```bash
# Remove the InferenceService and the shim service (both are in the manifest)
oc delete -f deploy/openshift-deploy.yaml

# Remove the whole project
oc delete project kcd-face-swapper
```