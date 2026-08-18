# Frontend Tenant Selection and Authenticated API Integration

## Objective

Connect the SvelteKit UI to the reviewed backend Firebase/membership contract. Users must sign in through Firebase, bootstrap or select an RTI tenant, and perform API calls with a current Firebase ID token plus an authorized selected tenant header.

## Dependencies

This task depends on the API contract from `01-backend-firebase-and-memberships.md`:

- `GET /auth/session`
- `POST /auth/tenants`
- `Authorization: Bearer <Firebase ID token>`
- `X-RTI-Tenant-Id` for tenant-scoped requests

Do not hard-code an endpoint shape before confirming the reviewed backend implementation.

## Scope

Work only in `C:\repos\rti\frontend\`. Preserve the existing SvelteKit route structure, prototype-derived design, and assets.

Relevant current files:

- `src/lib/auth/firebase.svelte.ts` — browser-only Firebase configuration, shared auth state, sign-in, sign-out, and current-token helper.
- `src/lib/auth/safeTarget.ts` — validated same-origin return paths.
- `src/lib/api/rti.ts` — API client currently obtains a Firebase ID token at request time.
- `src/routes/+layout.svelte` and `src/routes/login/+page.svelte` — auth guard and sign-in UI.
- `src/dashboard/`, `src/new-project/`, `src/project/` — existing feature UI and local state.

## Required implementation

### Tenant session state

1. Add a typed frontend representation for the backend session, tenant, membership, and role response.
2. After Firebase auth restoration or sign-in, fetch `GET /auth/session` using the current ID token.
3. If the user has zero memberships, present an existing-design-consistent tenant/workspace creation flow that calls `POST /auth/tenants` with name only.
4. If the user has one membership, select it automatically unless the product UI needs a selection confirmation.
5. If the user has multiple memberships, provide an accessible tenant switcher. Do not let a user type an arbitrary tenant ID into normal UI.
6. Keep the selected tenant in browser session-scoped UI state. If persistence is added, validate it against the refreshed session before using it. Never persist a raw Firebase ID token.
7. On sign-out, clear tenant/session UI state before navigating to `/login`.

### API client

1. Evolve `RtiApiClient` so every tenant-scoped request receives both the live Firebase token and current selected tenant ID.
2. Attach `X-RTI-Tenant-Id` only to routes that require it. Authentication bootstrap/session routes must follow the reviewed backend contract.
3. Surface 401 and 403 as user-safe session/permission states. Do not display token errors, raw backend verifier text, or network internals.
4. Use request-time token retrieval through `getFirebaseIdToken()`; do not cache, parse, or log tokens.
5. Keep an injectable API adapter or mocked transport seam for browser tests.

### UI and route behavior

1. Preserve the existing `/login` behavior and safe `next` handling.
2. Do not render data-dependent workspace routes as authenticated/usable before Firebase restoration and tenant session initialization finish.
3. Avoid redirect loops when session loading fails or a user has no memberships.
4. Add loading, empty, retry, and denied states that match existing typography, colors, spacing, and assets.
5. Use Svelte 5 runes for new local state. Avoid legacy stores and legacy event directive syntax.
6. Use `$app/paths` `resolve()` for internal navigation and links. Any dynamic navigation target must remain validated by `safeTarget` or a typed route builder.

## Security constraints

- Browser code may include Firebase web configuration, but no service-account credentials or private keys.
- Firebase client configuration must stay in `PUBLIC_FIREBASE_*` environment variables and documented in `.env.example`.
- Do not decode Firebase JWTs in the browser for authorization decisions.
- Do not treat a client-selected tenant as trusted without the backend session membership check.
- Do not put tenant IDs or Firebase tokens in external redirect URLs.

## Tests and validation

Add tests appropriate to the existing frontend test setup. If a browser test framework is absent, propose the smallest compatible addition rather than adding a broad stack without approval.

At minimum cover:

1. Session with no membership shows tenant bootstrap.
2. Session with one membership selects it and sends its header for tenant-scoped API calls.
3. Switching tenant changes the header and refreshes data safely.
4. 401 returns to a safe sign-in/session-recovery state.
5. 403 displays permission feedback without exposing internals.
6. Sign-out clears selected tenant state.

Run:

```powershell
cd C:\repos\rti\frontend
$env:NODE_OPTIONS='--use-system-ca'
pnpm check
pnpm build
```

Run `svelte-mcp svelte-autofixer` on every changed `.svelte` and `.svelte.ts` file, then address actual issues before handoff.

## Deliverables

- Typed tenant session and selected-tenant state.
- Backend session/bootstrap integration with user-safe states.
- API client header wiring and tests.
- A report naming the exact backend contract consumed, changed files, validation, and any implementation assumption that still requires backend confirmation.
