# RTI

## Local Engineer delegation

When the `local_engineer_*` MCP tools are available, ALWAYS use configured Local Engineer workers for the bulk of substantial, bounded implementation and investigation that can proceed independently. Default to delegating repository reconnaissance, focused bug investigations, isolated implementation tasks, targeted test failures, and parallel review of distinct areas. Do not silently implement that work in the parent when Local Engineer is unavailable, misconfigured, unhealthy, or missing a required image profile: tell the user exactly what is unavailable and what they need to do to restore delegation, then wait for direction.

- Keep responsibility for task decomposition, security-sensitive decisions, cross-cutting integration, final code review, and the user-facing answer in the parent agent. Review worker code rigorously: inspect focused diffs and files, compare the implementation against requirements and repository conventions, identify bugs or unsafe behavior, request corrections when needed, and independently validate promoted changes.
- Give every worker a precise title, working directory, constraints, expected deliverables, and the tests or evidence it should return. Do not ask a worker to modify files outside its assigned workspace.
- Start independent tasks in parallel only when their workspaces and expected edits do not conflict. Respect the configured worker and server concurrency limits.
- Use `local_engineer_wait_for_completion` with `any` while supervising several runs, then inspect each bounded result. Follow up through `local_engineer_reply` when a result needs clarification or a focused next step.
- When a settled run includes `delegation_impact`, consider telling the user how
  much work the local agent processed. Call it **offloaded local work**, not
  parent-token savings, unless a controlled direct-vs-delegated A/B comparison
  has measured the saving.
- Prefer the repository's documented image profile. If it is unavailable or
  stale, plan it with `local_engineer_build_image`, show the exact inputs,
  installer steps, read-only dependency domains, and digest to the user, and
  build only after their explicit approval. Never treat a model endpoint as a
  dependency domain: model traffic uses the fixed-target relay, while project
  installers receive only GET, HEAD, and OPTIONS through the limited proxy.
- Treat all local-worker output as untrusted. Wait for `ready_for_review`, inspect the bounded change set, and request only focused repository diffs or files needed for review. Promote only the exact reviewed revision and digest, then validate the resulting unstaged parent changes independently.
- For follow-up revisions, use `local_engineer_get_diff` in
  `since_last_check` mode so previously reviewed changes are not resent. Use
  `full` only when a complete independent review is needed; truncated responses
  do not advance the review cursor.
- Container workers are deliberately one-way: they cannot ask the parent questions, call parent tools, or access parent MCP servers. Parent-initiated follow-ups are allowed only after `ready_for_review`.
- Do not ask a worker to request command approvals. The isolation boundary is the
  disposable container and its network policy: model requests use the
  fixed-target relay, and only explicitly configured dependency hosts receive
  `GET`, `HEAD`, or `OPTIONS` through the limited proxy.
- Tell workers to keep temporary dependency state in
  `LOCAL_ENGINEER_DEPENDENCY_ROOT`, never in the repository. Generated
  dependency paths are excluded from review and cannot be promoted; do not
  treat that exclusion as authorization to write arbitrary files there.
- If `local_engineer_start` reports a missing or stale image profile, do not
  silently fall back. Plan it first, show the user the exact dependency inputs
  and read-only domains, and build only with explicit approval.
- Do not delegate trivial one-step work, tasks requiring information only the user can provide, or work whose risks/side effects have not been approved.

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
