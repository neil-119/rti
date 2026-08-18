# Runner Model Catalog and Future Download Contract

## Objective

Prepare RTI for runners that can advertise and eventually obtain approved Hugging Face models, including examples such as Minimax H3. This task deliberately does not implement a model download, model execution, credentialed Hugging Face access, or model loading.

## Scope

Touch `C:\repos\rti\runner\`, `C:\repos\rti\backend\`, and `C:\repos\rti\frontend\` only where needed for a typed catalog/control-plane contract and UI. Do not add a downloader, a Hugging Face client, background transfer, model binary storage, or model execution engine.

## Product requirements

1. Users need to see runner capabilities and model readiness when queueing takes.
2. Runners need a future-safe way to report which model identifiers and versions they support or already have.
3. Control-plane responses must be metadata only.
4. A future download design must be policy-gated, integrity-checked, quota-aware, and user-controlled before it can be enabled.

## Required implementation

### Domain contract

1. Define a minimal model descriptor containing only metadata such as provider, model ID, display name, version/revision, capability tags, runtime requirements, license status, size estimate, and readiness state.
2. Define runner-reported model inventory metadata: model descriptor reference, installed/available/unavailable state, compatibility state, and non-sensitive diagnostic code.
3. Define a future model acquisition request state machine, for example: requested, awaiting_approval, policy_denied, unsupported, queued, transferring, verified, available, failed, cancelled. Only the metadata/schema should be implemented now.
4. Add server-side validation for identifiers, bounded strings, allowed readiness states, and maximum inventory length. Do not accept arbitrary URLs, local paths, shell arguments, executable names, or opaque binary metadata.
5. Ensure model inventory and requests remain tenant-scoped and runner-bound.

### UI

1. Update the model picker and runner/take UI to use typed catalog/inventory data rather than hard-coded model assumptions.
2. Clearly distinguish “available on selected runner,” “not installed,” “unsupported,” and “future download not yet enabled.”
3. Do not offer a clickable action that appears to download a model. If showing a future acquisition control, it must be disabled and explicitly labelled as unavailable.
4. Do not expose private runner filesystem locations, local cache paths, credentials, or raw error logs.

### Documentation

Create a short design note describing the approval required before model downloads are enabled:

- trusted Hugging Face source/revision allowlist;
- license review and user acceptance;
- content digest/signature verification;
- disk-space and bandwidth quotas;
- resumable/cancellable transfer behavior;
- secure destination directory and no arbitrary path selection;
- malware/supply-chain scanning decision;
- whether downloads must use direct peer transfer versus an approved registry path;
- model execution sandboxing and resource limits.

## Explicit exclusions

- No `huggingface_hub`, `hf_transfer`, Git LFS, curl, wget, or custom HTTP downloader.
- No Hugging Face API token handling.
- No model binary/database/cloud upload.
- No model loading, inference, process spawning, or generation.
- No automatic behavior based on a runner message that changes local files.

## Tests

Add unit/API/UI tests for:

1. Invalid model IDs, URLs, paths, and oversized inventories are rejected.
2. Inventory is isolated by tenant and runner.
3. UI accurately renders readiness states and disabled acquisition state.
4. No endpoint or UI flow creates a transfer/download job.

## Deliverables

- Typed model catalog and runner inventory contract.
- Design-consistent UI readiness states.
- A documented future download approval checklist.
- Tests proving no download/execution path has been introduced.
