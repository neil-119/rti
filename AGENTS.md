# RTI

## Delegation

Do not use Local Engineer workers for this repository. Implement directly by default. When a small, bounded implementation task benefits from delegation, use the strongest available reasoning model.

Security and code reviews must always be performed by the strongest available cyber/security-capable reasoning model (highest available model and reasoning tier in the harness). The primary agent may perform the review itself when running at that tier; a separate reviewer is not required. Lightweight or fast-tier model reviews do not satisfy this requirement.

## Local Docker deployment

- Build/deploy/inspect/destroy the local-only stack with Docker Compose and
  `scripts/deploy-docker.ps1` (actions `Build`, `Deploy`, `Status`, `Logs`,
  `Destroy`). `Destroy` requires the explicit `-ConfirmDestroy` switch to remove volumes.
- Legacy Rust web backend (`archive/backend/`) and SvelteKit studio frontend (`archive/frontend/`) have been archived.
- Local container lives in Docker Compose:
  - `server`: ports `8081` and `3000` (mapped to container `8080`), running the Node.js/TypeScript Control-Plane, SQLite store (`/data/rti.sqlite` on volume `rti-sqlite-data`), Model Context Protocol (`/mcp`) server, and interactive Generative UI widgets (`/widgets/sequence-stitcher`, `/widgets/take-config`, `/widgets/take-player`).
- Custom image is built locally (`server/Dockerfile`) with local Docker daemon cache. There is no remote image publication (custom images are never pushed to a remote application registry); the first build may pull public base images from upstream registries (e.g. `node:22-alpine`).
- Test auth (`RTI_ALLOW_TEST_AUTH=true`) is permitted only in the local deploy
  configuration and must never be used in shared or production environments.
- **Deploy for human testing.** After any change to the `server` source, run
  `scripts/deploy-docker.ps1 Build` then `scripts/deploy-docker.ps1 Deploy`
  before telling the user the work is done. The user tests in their browser via
  `http://localhost:3000` (Interactive Sequence Stitcher & Widgets) and `http://localhost:8081` (Control-Plane & MCP API).

## Model Weight File Format Policy

- **ONLY `.safetensors` file format is permitted** for all model weights, checkpoints, embeddings, and tensors across RTI (runners, server, widgets, and pipelines).
- Legacy, unsafe, or executable formats such as `.ckpt`, `.pt`, `.bin`, `.pth`, `.pickle`, or raw Python pickle serializations are **strictly prohibited** due to arbitrary code execution security vulnerabilities and inconsistent memory-mapping behavior.
- All model discovery, quantization catalogs, runner downloads, and runtime model loading must strictly enforce and validate the `.safetensors` format.
