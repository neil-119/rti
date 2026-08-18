# Frontend Workspace Workflows, Routes, and Sidebars

## Objective

Turn the design-preserving SvelteKit migration into a working RTI workspace. All visible navigation, sidebars, hierarchy pages, project workflows, take creation, and runner queue interactions must be connected to real frontend state and reviewed backend APIs.

## Dependencies

Coordinate with:

- `01-backend-firebase-and-memberships.md` for tenancy and authorization.
- `02-frontend-tenant-auth-and-api.md` for session state and authenticated API client behavior.

Do not duplicate those tasks. This task consumes their stable interfaces.

## Scope

Work in `C:\repos\rti\frontend\` only. Preserve the existing visual design, spacing, typography, icon approach, illustration assets, and component organization.

Important existing UI areas:

- `src/dashboard/` — dashboard, project cards, top bar, sidebar, runner card, onboarding.
- `src/new-project/` — multi-step project creation flow and its local state.
- `src/project/` — project detail layout, project sidebar, tabs, scene modal, model picker, take rows, season and take views.
- `src/routes/` — SvelteKit routes for dashboard, projects, project detail, new project, runners, assets, chat, help, and settings.

## Required implementation

### Route and navigation audit

1. Inventory every visible link, button, menu item, card action, sidebar item, and route in the current frontend.
2. For each action, make it do one of the following:
   - navigate to a real implemented route;
   - invoke a reviewed backend operation and update displayed state; or
   - clearly label the feature as intentionally unavailable with a non-deceptive placeholder state.
3. Remove or replace remaining custom router behavior. Use SvelteKit route folders and `$app/navigation`/`$app/paths` exclusively.
4. Ensure deep links to projects and pages work after refresh and that invalid IDs yield a controlled not-found/empty state.
5. Keep all internal navigation base-path-safe through `resolve()`.

### Hierarchy workflows

1. Wire creation/list/detail behavior for teams, projects, seasons, episodes, scenes, and takes to the reviewed API.
2. Preserve parent-child hierarchy constraints in UI: a child cannot be created without selecting an allowed parent.
3. Replace hard-coded demo data with typed API queries where the API is ready. Retain fixture data only behind explicit development/demo boundaries.
4. Refresh or invalidate cached local state after mutations without a full page reload.
5. Give mutations idempotency-safe user interaction: disabled submit while pending, clear error recovery, and no duplicate creation from double clicks.

### Takes and runner queueing

1. Allow users to create a take from the intended project/scene workflow.
2. Show the resulting take state accurately: queued, received, and future states without claiming generation occurred.
3. Show queue target/runner information only from reviewed backend responses.
4. If no eligible runner exists, present a clear actionable state rather than silently queueing a misleading request.
5. Keep the invariant that runner receipt means received, not completed.

### Runners page

1. Implement the runners page using real runner list/health data when available.
2. Add clearly labeled placeholder download links for the desktop runner for supported platforms. They may point to `#` only if visibly disabled and accompanied by “coming soon”; do not represent unavailable binaries as downloads.
3. Provide runner status, last-seen/inbox state, and queue-oriented empty states without exposing sensitive device metadata.

### Placeholder pages

For `/assets`, `/chat`, `/help`, and `/settings`, either implement the agreed minimum behavior or ensure each page provides useful navigation and an explicit scoped placeholder. Do not leave dead sidebar links or blank pages.

## UX and implementation constraints

- Use existing components before creating parallel design systems.
- New Svelte code must use runes mode, keyed `{#each}` blocks for identified records, modern `onclick` handlers, and `$derived` rather than effects for computed state.
- Effects may drive navigation or external API synchronization only when no direct event handler/derived alternative exists.
- Do not use local storage for Firebase tokens.
- Do not give frontend code authority to bypass backend tenant authorization.
- Do not implement media generation, direct model downloads, or cloud asset transfer in this task.

## Tests and validation

Add or expand tests around the most valuable user paths:

1. Navigation map has no dead internal destination.
2. New project creates expected hierarchy under selected tenant.
3. Project detail deep link loads its data and handles missing project.
4. Take creation queues exactly one job for one submit action.
5. Runner receipt displays received and never completed.
6. Runners page clearly distinguishes active, unavailable, and no-runner states.

Run Svelte autofixer on every changed Svelte file, then:

```powershell
cd C:\repos\rti\frontend
$env:NODE_OPTIONS='--use-system-ca'
pnpm check
pnpm build
```

## Deliverables

- A route/action inventory with all actions marked implemented, intentionally unavailable, or deferred.
- Typed data access and view state for implemented workflows.
- Updated UI tests and validation report.
- No visual redesign or asset replacement without explicit review.
