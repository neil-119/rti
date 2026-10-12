# RTI

## Delegation

Do not use Local Engineer workers for this repository. Implement directly by default. When a small, bounded implementation task benefits from delegation, use Luna agents with Max reasoning.

Security and code reviews must always be performed by GPT-6.1 Sol with High or Max reasoning. The primary agent may perform the review itself when running that model and reasoning level; a separate reviewer is not required. Luna reviews do not satisfy this requirement.

## Local Rancher Desktop deployment

- Build/deploy/test/inspect/destroy the local-only stack with
  `scripts/deploy-rancher.ps1` (actions `Build`, `Deploy`, `Test`, `Status`,
  `Destroy`). `Destroy` requires the explicit `-ConfirmDestroy` switch.
- The guard refuses any cluster whose in-VM Kubernetes API endpoint is not
  exactly `https://127.0.0.1:6443`, verified via the bundled `kubectl`; it
  deliberately does not trust the context name. `rdctl info` is used only as
  the Rancher Desktop availability check.
- Local manifests live under `deploy/` and target the `rti` namespace (frontend,
  backend, and an ephemeral MongoDB with no persistent volume). `Deploy` applies
  only `deploy/00-03`; `Test` applies `deploy/04-e2e-job.yaml`.
- Custom images are built locally into Rancher Desktop (`rti/frontend:local`,
  `rti/backend:local`, `rti/e2e:local`) and run with `imagePullPolicy: Never`.
  There is no remote image publication (custom images are never pushed to a
  remote application registry); the first build may still pull public base
  images from their upstream registries (e.g. `node:22-alpine`, `rust`,
  `debian`, `mongo:7`). No AKS, Docker Desktop, remote application registry, or
  insecure TLS is used.
- Rancher Desktop's K3s node is Docker-backed (`docker://`). The helper uses
  its in-VM Docker daemon, not `nerdctl` or a containerd image namespace; no
  host Docker Desktop daemon is used.
- Test auth (`RTI_ALLOW_TEST_AUTH=true`) is permitted only in the local deploy
  manifest and must never be used in shared or production environments.
- **Always deploy for human testing.** After any change to the frontend or
  backend source, run `scripts/deploy-rancher.ps1 Build` then
  `scripts/deploy-rancher.ps1 Deploy` before telling the user the work is done.
  The user tests in their browser via `kubectl port-forward`; changes that are
  not deployed to the local cluster are not testable and are not considered
  complete.

## Model Weight File Format Policy

- **ONLY `.safetensors` file format is permitted** for all model weights, checkpoints, embeddings, and tensors across RTI (runners, backend, frontend, and pipelines).
- Legacy, unsafe, or executable formats such as `.ckpt`, `.pt`, `.bin`, `.pth`, `.pickle`, or raw Python pickle serializations are **strictly prohibited** due to arbitrary code execution security vulnerabilities and inconsistent memory-mapping behavior.
- All model discovery, quantization catalogs, runner downloads, and runtime model loading must strictly enforce and validate the `.safetensors` format.
