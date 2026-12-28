import type { AuthRequest, OAuthHelpers } from '@cloudflare/workers-oauth-provider';
import { sha256Base64Url, sha256Hex, timingSafeEqualStr } from '@rti/core';
import { CURRENT_TERMS_VERSION, TERMS_TEXT, TERMS_TITLE } from './terms.ts';
import type { OAuthClientRecord, OAuthTokenRecord, RtiStore, WorkerAuthContext } from './types.ts';

export { sha256Base64Url, sha256Hex, timingSafeEqualStr };

const ACCESS_TOKEN_TTL_SEC = 3600;
const REFRESH_TOKEN_TTL_SEC = 14 * 24 * 3600;
const AUTH_CODE_TTL_SEC = 300;
const MAX_OAUTH_BODY_BYTES = 16 * 1024;
const MAX_OAUTH_STATE_LEN = 512;
const ALLOWED_SCOPES = new Set(['mcp:tools', 'mcp:resources']);
const PKCE_S256_REGEX = /^[A-Za-z0-9_-]{43}$/;

export const AUTH_HTML_SECURITY_HEADERS: Record<string, string> = {
  'X-Frame-Options': 'DENY',
  'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff',
  'Strict-Transport-Security': 'max-age=31536000; includeSubDomains',
  'Cache-Control': 'no-store',
  'Content-Security-Policy':
    "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; script-src 'self' 'unsafe-inline' https://www.gstatic.com https://apis.google.com; style-src 'self' 'unsafe-inline'; img-src 'self' data: https:; connect-src 'self' https://identitytoolkit.googleapis.com https://securetoken.googleapis.com https://*.firebaseapp.com https://*.googleapis.com; frame-src https://*.firebaseapp.com https://accounts.google.com"
};

function publicCorsHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, Accept',
    'Access-Control-Expose-Headers': 'Retry-After, WWW-Authenticate',
    ...extra
  };
}

function oauthJson(
  data: unknown,
  status = 200,
  extra: Record<string, string> = {},
  includeWildcardCors = true
): Response {
  const hdrs = includeWildcardCors
    ? publicCorsHeaders({ 'Content-Type': 'application/json; charset=utf-8', ...extra })
    : { 'Content-Type': 'application/json; charset=utf-8', ...extra };
  return new Response(JSON.stringify(data), {
    status,
    headers: hdrs
  });
}

function oauthError(
  error: string,
  description: string,
  status = 400,
  extraFields: Record<string, unknown> = {},
  includeWildcardCors = true
): Response {
  return oauthJson(
    { error, error_description: description, ...extraFields },
    status,
    { 'Cache-Control': 'no-store' },
    includeWildcardCors
  );
}

function escHtml(input: string): string {
  return input
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function safeJsonScript(value: unknown): string {
  return JSON.stringify(value)
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

function toBase64Url(bytes: Uint8Array): string {
  let bin = '';
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function fromBase64Url(input: string): Uint8Array | null {
  if (!input || !/^[A-Za-z0-9_-]+$/.test(input)) return null;
  try {
    const padded = input.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (input.length % 4)) % 4);
    const bin = atob(padded);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  } catch {
    return null;
  }
}

async function deriveCodeAesKey(code: string, usages: Array<'encrypt' | 'decrypt'>): Promise<CryptoKey> {
  const material = await crypto.subtle.digest(
    'SHA-256',
    new TextEncoder().encode(`rti-runner-code-enc-v1:${code}`)
  );
  return crypto.subtle.importKey('raw', material, { name: 'AES-GCM' }, false, usages);
}

export async function encryptWithCode(code: string, plaintext: string): Promise<string> {
  const key = await deriveCodeAesKey(code, ['encrypt']);
  const iv = new Uint8Array(12);
  crypto.getRandomValues(iv);
  const ctBuf = await crypto.subtle.encrypt(
    { name: 'AES-GCM', iv: iv as unknown as BufferSource },
    key,
    new TextEncoder().encode(plaintext)
  );
  return `v1:${toBase64Url(iv)}:${toBase64Url(new Uint8Array(ctBuf))}`;
}

export async function decryptWithCode(code: string, sealed: string): Promise<string | null> {
  const parts = sealed.split(':');
  if (parts.length !== 3 || parts[0] !== 'v1') return null;
  const iv = fromBase64Url(parts[1]);
  const ct = fromBase64Url(parts[2]);
  if (!iv || iv.length !== 12 || !ct || ct.length < 16) return null;
  try {
    const key = await deriveCodeAesKey(code, ['decrypt']);
    const ptBuf = await crypto.subtle.decrypt(
      { name: 'AES-GCM', iv: iv as unknown as BufferSource },
      key,
      ct as unknown as BufferSource
    );
    return new TextDecoder().decode(ptBuf);
  } catch {
    return null;
  }
}

export function randomToken(prefix: string, byteLength = 32): string {
  const buf = new Uint8Array(byteLength);
  crypto.getRandomValues(buf);
  return `${prefix}${toBase64Url(buf)}`;
}

export function isValidPkceS256Challenge(challenge: string): boolean {
  return PKCE_S256_REGEX.test(challenge);
}

export function validateRedirectUri(raw: string): boolean {
  if (!raw || raw.length > 1024) return false;
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    return false;
  }
  if (parsed.username || parsed.password || parsed.hash) return false;
  if (parsed.protocol === 'https:') {
    return Boolean(parsed.hostname);
  }
  if (parsed.protocol === 'http:') {
    return parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]';
  }
  return false;
}

function isLoopbackHttpUrl(parsed: URL): boolean {
  return (
    parsed.protocol === 'http:' &&
    (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]') &&
    !parsed.username &&
    !parsed.password &&
    !parsed.hash
  );
}

export function matchesRegisteredRedirectUri(registeredUris: string[], requestedUri: string): boolean {
  if (!validateRedirectUri(requestedUri)) return false;
  if (registeredUris.includes(requestedUri)) return true;
  let reqUrl: URL;
  try {
    reqUrl = new URL(requestedUri);
  } catch {
    return false;
  }
  if (!isLoopbackHttpUrl(reqUrl)) return false;
  for (const registered of registeredUris) {
    let regUrl: URL;
    try {
      regUrl = new URL(registered);
    } catch {
      continue;
    }
    if (!isLoopbackHttpUrl(regUrl)) continue;
    if (
      reqUrl.protocol === regUrl.protocol &&
      reqUrl.hostname === regUrl.hostname &&
      reqUrl.pathname === regUrl.pathname &&
      reqUrl.search === regUrl.search
    ) {
      return true;
    }
  }
  return false;
}

function normalizeAndValidateScope(rawScope: unknown): string | null {
  if (rawScope === undefined || rawScope === null || String(rawScope).trim() === '') {
    return 'mcp:tools mcp:resources';
  }
  const tokens = String(rawScope)
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (tokens.length === 0 || tokens.length > 5) return null;
  const unique: string[] = [];
  for (const tok of tokens) {
    if (!ALLOWED_SCOPES.has(tok)) return null;
    if (!unique.includes(tok)) unique.push(tok);
  }
  return unique.join(' ');
}

function isValidResource(resource: string | null, baseUrl: string): boolean {
  if (!resource) return true;
  const normalized = resource.replace(/\/+$/, '');
  const baseNormalized = baseUrl.replace(/\/+$/, '');
  return normalized === baseNormalized || normalized === `${baseNormalized}/mcp`;
}

export async function readLimitedBody(
  req: Request,
  maxBytes: number
): Promise<{ ok: true; text: string } | { ok: false; response: Response }> {
  const lenHdr = req.headers.get('content-length');
  if (lenHdr) {
    const parsedLen = Number(lenHdr);
    if (Number.isFinite(parsedLen) && parsedLen > maxBytes) {
      return {
        ok: false,
        response: oauthError('invalid_request', `Request payload exceeds ${maxBytes} byte limit.`, 413)
      };
    }
  }
  const buf = await req.arrayBuffer();
  if (buf.byteLength > maxBytes) {
    return {
      ok: false,
      response: oauthError('invalid_request', `Request payload exceeds ${maxBytes} byte limit.`, 413)
    };
  }
  return { ok: true, text: new TextDecoder().decode(buf) };
}

async function parseTokenRequestBody(
  req: Request
): Promise<{ ok: true; params: Record<string, string> } | { ok: false; response: Response }> {
  const read = await readLimitedBody(req, MAX_OAUTH_BODY_BYTES);
  if (!read.ok) return read;
  const raw = read.text;
  if (!raw.trim()) return { ok: true, params: {} };
  const contentType = (req.headers.get('content-type') || '').toLowerCase();
  if (contentType.includes('application/json')) {
    try {
      const obj = JSON.parse(raw) as Record<string, unknown>;
      const out: Record<string, string> = {};
      for (const [k, v] of Object.entries(obj)) {
        if (typeof v === 'string') out[k] = v;
      }
      return { ok: true, params: out };
    } catch {
      return { ok: true, params: {} };
    }
  }
  const params = new URLSearchParams(raw);
  const out: Record<string, string> = {};
  for (const [k, v] of params.entries()) {
    out[k] = v;
  }
  return { ok: true, params: out };
}

export function handleProtectedResourceMetadata(baseUrl: string): Response {
  return oauthJson({
    resource: `${baseUrl}/mcp`,
    authorization_servers: [baseUrl],
    bearer_methods_supported: ['header'],
    scopes_supported: ['mcp:tools', 'mcp:resources'],
    resource_documentation: 'https://github.com/neil-119/rti#readme'
  });
}

export function handleAuthServerMetadata(baseUrl: string): Response {
  return oauthJson({
    issuer: baseUrl,
    authorization_endpoint: `${baseUrl}/oauth/authorize`,
    token_endpoint: `${baseUrl}/oauth/token`,
    registration_endpoint: `${baseUrl}/oauth/register`,
    revocation_endpoint: `${baseUrl}/oauth/revoke`,
    response_types_supported: ['code'],
    response_modes_supported: ['query'],
    grant_types_supported: ['authorization_code', 'refresh_token'],
    token_endpoint_auth_methods_supported: ['none'],
    code_challenge_methods_supported: ['S256'],
    scopes_supported: ['mcp:tools', 'mcp:resources'],
    service_documentation: 'https://rti.ai'
  });
}

export async function handleOAuthRegister(req: Request, store: RtiStore): Promise<Response> {
  const read = await readLimitedBody(req, MAX_OAUTH_BODY_BYTES);
  if (!read.ok) return read.response;

  let body: Record<string, unknown>;
  try {
    body = JSON.parse(read.text) as Record<string, unknown>;
  } catch {
    return oauthError('invalid_client_metadata', 'Request body must be valid JSON.');
  }

  const rawRedirectUris = body.redirect_uris;
  if (!Array.isArray(rawRedirectUris) || rawRedirectUris.length === 0 || rawRedirectUris.length > 20) {
    return oauthError('invalid_redirect_uri', 'redirect_uris must be a non-empty array of valid URIs.');
  }
  const redirectUris: string[] = [];
  for (const u of rawRedirectUris) {
    if (typeof u !== 'string' || !validateRedirectUri(u)) {
      return oauthError(
        'invalid_redirect_uri',
        'Each redirect_uri must be https:// or loopback http:// (localhost, 127.0.0.1, [::1]) without credentials or URL fragments.'
      );
    }
    redirectUris.push(u);
  }

  const requestedAuthMethod = body.token_endpoint_auth_method;
  if (requestedAuthMethod !== undefined && requestedAuthMethod !== 'none') {
    return oauthError(
      'invalid_client_metadata',
      'Only public PKCE clients (token_endpoint_auth_method: "none") are supported.'
    );
  }

  const clientName =
    typeof body.client_name === 'string' && body.client_name.trim()
      ? body.client_name.trim().slice(0, 120)
      : 'MCP Client';
  const grantTypes = Array.isArray(body.grant_types)
    ? body.grant_types.filter((g): g is string => g === 'authorization_code' || g === 'refresh_token')
    : ['authorization_code', 'refresh_token'];
  const responseTypes = Array.isArray(body.response_types)
    ? body.response_types.filter((r): r is string => r === 'code')
    : ['code'];

  const now = Math.floor(Date.now() / 1000);
  const client: OAuthClientRecord = {
    client_id: randomToken('rti_client_', 16),
    client_name: clientName,
    redirect_uris: redirectUris,
    grant_types: grantTypes.length > 0 ? grantTypes : ['authorization_code', 'refresh_token'],
    response_types: responseTypes.length > 0 ? responseTypes : ['code'],
    token_endpoint_auth_method: 'none',
    created_at: now
  };
  await store.createOAuthClient(client);

  return oauthJson(
    {
      client_id: client.client_id,
      client_name: client.client_name,
      redirect_uris: client.redirect_uris,
      grant_types: client.grant_types,
      response_types: client.response_types,
      token_endpoint_auth_method: client.token_endpoint_auth_method,
      client_id_issued_at: now
    },
    201
  );
}

export async function handleOAuthAuthorizeGet(
  url: URL,
  store: RtiStore,
  baseUrl: string,
  req?: Request,
  oauthProvider?: OAuthHelpers
): Promise<Response> {
  let clientId = '';
  let clientName = 'MCP Client';
  let redirectUri = '';
  let codeChallenge = '';
  let codeChallengeMethod = '';
  let state = '';
  let scope = '';
  let resource = '';
  let parsedOAuthReq: AuthRequest | null = null;

  if (oauthProvider && req) {
    try {
      parsedOAuthReq = await oauthProvider.parseAuthRequest(req);
    } catch (err) {
      const code =
        err && typeof err === 'object' && 'code' in err && typeof (err as { code?: unknown }).code === 'string'
          ? (err as { code: string }).code
          : 'invalid_request';
      const desc =
        err && typeof err === 'object' && 'description' in err && typeof (err as { description?: unknown }).description === 'string'
          ? (err as { description: string }).description
          : err instanceof Error
            ? err.message
            : 'Invalid OAuth authorization request.';
      return oauthError(code, desc, 400, {}, false);
    }
    clientId = parsedOAuthReq.clientId;
    redirectUri = parsedOAuthReq.redirectUri;
    codeChallenge = parsedOAuthReq.codeChallenge || '';
    codeChallengeMethod = parsedOAuthReq.codeChallengeMethod || '';
    state = parsedOAuthReq.state || '';
    resource = parsedOAuthReq.resource || '';
    const rawJoinedScope = parsedOAuthReq.scope.join(' ');
    const normalized = normalizeAndValidateScope(rawJoinedScope);
    if (!normalized) {
      return oauthError('invalid_scope', 'Requested scope is not supported.', 400, {}, false);
    }
    scope = normalized;
    if (!isValidPkceS256Challenge(codeChallenge) || codeChallengeMethod !== 'S256') {
      return oauthError('invalid_request', 'Valid 43-char base64url PKCE S256 code_challenge is required.', 400, {}, false);
    }
    if (state.length > MAX_OAUTH_STATE_LEN) {
      return oauthError('invalid_request', `state must not exceed ${MAX_OAUTH_STATE_LEN} characters.`, 400, {}, false);
    }
    const lookedUp = await oauthProvider.lookupClient(clientId);
    if (!lookedUp) {
      return oauthError('invalid_client', 'Unknown OAuth client_id.', 400, {}, false);
    }
    if (!matchesRegisteredRedirectUri(lookedUp.redirectUris, redirectUri)) {
      return oauthError('invalid_request', 'redirect_uri does not match registered client redirect URIs.', 400, {}, false);
    }
    clientName = lookedUp.clientName || clientId;
  } else {
    const responseType = (url.searchParams.get('response_type') || '').trim();
    clientId = (url.searchParams.get('client_id') || '').trim();
    redirectUri = (url.searchParams.get('redirect_uri') || '').trim();
    codeChallenge = (url.searchParams.get('code_challenge') || '').trim();
    codeChallengeMethod = (url.searchParams.get('code_challenge_method') || '').trim();
    state = (url.searchParams.get('state') || '').trim();
    const rawScope = url.searchParams.get('scope');
    const normalized = normalizeAndValidateScope(rawScope);
    resource = (url.searchParams.get('resource') || '').trim();

    if (responseType !== 'code') {
      return oauthError('unsupported_response_type', 'Only response_type=code is supported.', 400, {}, false);
    }
    if (state.length > MAX_OAUTH_STATE_LEN) {
      return oauthError('invalid_request', `state must not exceed ${MAX_OAUTH_STATE_LEN} characters.`, 400, {}, false);
    }
    if (!clientId) {
      return oauthError('invalid_request', 'Missing client_id.', 400, {}, false);
    }
    const client = await store.getOAuthClient(clientId);
    if (!client) {
      return oauthError('invalid_client', 'Unknown OAuth client_id.', 400, {}, false);
    }
    if (!redirectUri || !matchesRegisteredRedirectUri(client.redirect_uris, redirectUri)) {
      return oauthError('invalid_request', 'redirect_uri does not match registered client redirect URIs.', 400, {}, false);
    }
    if (!isValidPkceS256Challenge(codeChallenge) || codeChallengeMethod !== 'S256') {
      return oauthError('invalid_request', 'Valid 43-char base64url PKCE S256 code_challenge is required.', 400, {}, false);
    }
    if (!normalized) {
      return oauthError('invalid_scope', 'Requested scope is not supported.', 400, {}, false);
    }
    if (!isValidResource(resource || null, baseUrl)) {
      return oauthError('invalid_target', 'Requested resource indicator does not match this MCP server.', 400, {}, false);
    }
    scope = normalized;
    clientName = client.client_name;
  }

  const clientContext = {
    client_id: clientId,
    client_name: clientName,
    redirect_uri: redirectUri,
    code_challenge: codeChallenge,
    code_challenge_method: codeChallengeMethod,
    scope,
    resource: resource || null,
    state: state || null,
    terms_version: CURRENT_TERMS_VERSION
  };

  const html = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Authorize ${escHtml(clientName)} — RTI Cloud MCP</title>
  <style>
    :root { --bg:#080b12; --card:#101726; --border:rgba(148,163,184,.2); --text:#eef2ff; --muted:#94a3b8; --accent:#6366f1; --warn:#fbbf24; --ok:#34d399; --err:#f87171; }
    * { box-sizing: border-box; }
    body { margin:0; min-height:100vh; background:radial-gradient(circle at top,#18223d,#080b12 65%); color:var(--text); font-family:Inter,system-ui,-apple-system,sans-serif; display:flex; align-items:center; justify-content:center; padding:24px; }
    .card { width:100%; max-width:540px; background:var(--card); border:1px solid var(--border); border-radius:18px; padding:28px; box-shadow:0 24px 64px rgba(0,0,0,.45); }
    h1 { margin:0 0 8px; font-size:1.35rem; }
    .sub { color:var(--muted); font-size:.92rem; line-height:1.5; margin:0 0 14px; }
    .pill { display:inline-block; font-family:ui-monospace,monospace; font-size:.76rem; background:rgba(99,102,241,.16); color:#c7d2fe; border:1px solid rgba(99,102,241,.35); border-radius:999px; padding:4px 10px; margin-bottom:14px; }
    .notice { font-size:.78rem; color:#fde68a; background:rgba(251,191,36,.08); border:1px solid rgba(251,191,36,.28); border-radius:10px; padding:8px 10px; margin-bottom:14px; }
    .meta { background:rgba(15,23,42,.75); border:1px solid var(--border); border-radius:12px; padding:12px 14px; font-size:.84rem; margin-bottom:18px; }
    .meta div { margin:4px 0; color:var(--muted); word-break:break-all; }
    .meta strong { color:var(--text); }
    label { display:block; font-size:.82rem; color:#cbd5e1; margin-bottom:6px; }
    input[type=email], input[type=password] { width:100%; padding:10px 12px; border-radius:10px; border:1px solid var(--border); background:#090d16; color:var(--text); margin-bottom:12px; font-size:.92rem; }
    .btn { width:100%; padding:11px 14px; border-radius:10px; border:none; font-weight:600; font-size:.94rem; cursor:pointer; }
    .btn-primary { background:var(--accent); color:#fff; }
    .btn-primary:disabled { opacity:.55; cursor:not-allowed; }
    .btn-ghost { background:rgba(255,255,255,.06); color:var(--text); border:1px solid var(--border); margin-bottom:12px; }
    .terms-box { max-height:155px; overflow-y:auto; white-space:pre-wrap; font-family:ui-monospace,monospace; font-size:.74rem; line-height:1.45; color:#cbd5e1; background:#070a11; border:1px solid var(--border); border-radius:10px; padding:12px; margin:10px 0; }
    .check-row { display:flex; gap:10px; align-items:flex-start; font-size:.84rem; color:#e2e8f0; margin:10px 0 16px; cursor:pointer; }
    .check-row input { margin-top:3px; flex-shrink:0; }
    .status { margin-top:12px; padding:10px 12px; border-radius:10px; font-size:.85rem; display:none; }
    .status.err { display:block; background:rgba(248,113,113,.12); border:1px solid rgba(248,113,113,.35); color:#fecaca; }
    .status.ok { display:block; background:rgba(52,211,153,.12); border:1px solid rgba(52,211,153,.35); color:#a7f3d0; }
    .user-box { padding:12px 14px; border-radius:12px; border:1px solid rgba(52,211,153,.35); background:rgba(52,211,153,.08); margin-bottom:16px; font-size:.88rem; }
  </style>
</head>
<body>
  <div class="card">
    <div class="pill">RTI CLOUD MCP · OAUTH 2.1 + PKCE</div>
    <h1>Authorize ${escHtml(clientName)}</h1>
    <p class="sub">Sign in with your RTI Firebase account to grant this AI chat agent scoped access to your RTI Cloud MCP tools and local GPU runners.</p>
    <div class="notice">Dynamically registered OAuth client — verify the full redirect URL below before approving.</div>

    <div class="meta">
      <div><strong>Client:</strong> ${escHtml(clientName)} (<code>${escHtml(clientId)}</code>)</div>
      <div><strong>Full Redirect URI:</strong> <code>${escHtml(redirectUri)}</code></div>
      <div><strong>Scopes:</strong> ${escHtml(scope)}</div>
    </div>

    <div id="signin-section" style="display:none;">
      <form id="signin-form">
        <label for="oa-email">Email</label>
        <input id="oa-email" type="email" required autocomplete="email" placeholder="you@domain.com" />
        <label for="oa-pass">Password</label>
        <input id="oa-pass" type="password" required minlength="8" autocomplete="current-password" />
        <button id="signin-submit" type="submit" class="btn btn-primary">Sign In to Continue</button>
      </form>
      <p style="font-size:.82rem;color:var(--muted);margin:12px 0 0;text-align:center;">
        Need an account? <a href="https://rti.ai/#signup" target="_blank" rel="noopener noreferrer" style="color:#a5b4fc;">Create one at rti.ai</a>
      </p>
    </div>

    <div id="consent-section" style="display:none;">
      <div class="user-box">
        <div>Signed in as <strong id="user-label"></strong></div>
        <div id="terms-state" style="font-size:.78rem;color:var(--muted);margin-top:4px;"></div>
      </div>

      <div id="terms-block" style="display:none;">
        <div style="font-size:.84rem;font-weight:600;">${escHtml(TERMS_TITLE)}</div>
        <div class="terms-box">${escHtml(TERMS_TEXT)}</div>
        <label class="check-row">
          <input id="oa-terms-check" type="checkbox" />
          <span>I have read and agree to the Terms of Service &amp; Zero-Liability Agreement (v${escHtml(CURRENT_TERMS_VERSION)}), including the AS-IS warranty disclaimer and zero liability for outages, availability, or data breaches.</span>
        </label>
      </div>

      <button id="approve-btn" type="button" class="btn btn-primary">Approve &amp; Connect MCP Client</button>
      <button id="switch-btn" type="button" class="btn btn-ghost" style="margin-top:8px;margin-bottom:0;">Sign Out / Switch Account</button>
    </div>

    <div id="oa-status" class="status"></div>
  </div>

  <script>
    const OAUTH_CTX = ${safeJsonScript(clientContext)};
    const signinSection = document.getElementById('signin-section');
    const consentSection = document.getElementById('consent-section');
    const userLabel = document.getElementById('user-label');
    const termsState = document.getElementById('terms-state');
    const termsBlock = document.getElementById('terms-block');
    const termsCheck = document.getElementById('oa-terms-check');
    const approveBtn = document.getElementById('approve-btn');
    const switchBtn = document.getElementById('switch-btn');
    const signinForm = document.getElementById('signin-form');
    const statusEl = document.getElementById('oa-status');

    let fbCtx = null;
    let currentUser = null;
    let termsAlreadyAccepted = false;

    function showStatus(kind, msg) {
      statusEl.className = 'status ' + kind;
      statusEl.textContent = msg;
    }

    async function refreshUserPanel(user) {
      currentUser = user;
      if (!user) {
        signinSection.style.display = 'block';
        consentSection.style.display = 'none';
        return;
      }
      signinSection.style.display = 'none';
      consentSection.style.display = 'block';
      userLabel.textContent = user.email || user.uid;
      try {
        const idToken = await user.getIdToken();
        const stRes = await fetch('/api/terms/status', {
          headers: { Authorization: 'Bearer ' + idToken }
        });
        const stJson = await stRes.json();
        termsAlreadyAccepted = Boolean(stJson && stJson.accepted);
        if (termsAlreadyAccepted) {
          termsBlock.style.display = 'none';
          termsState.textContent = 'Terms v' + OAUTH_CTX.terms_version + ' accepted (' + (stJson.acceptance?.accepted_at_iso || 'verified') + ')';
        } else {
          termsBlock.style.display = 'block';
          termsState.textContent = 'Please accept the Zero-Liability Agreement below before authorizing.';
        }
      } catch (err) {
        termsBlock.style.display = 'block';
        termsAlreadyAccepted = false;
        termsState.textContent = 'Unable to verify terms status cleanly; acceptance required below.';
      }
    }

    async function initFirebase() {
      const cfgRes = await fetch('/api/auth-config');
      const cfgJson = await cfgRes.json();
      if (!cfgJson || !cfgJson.configured || !cfgJson.firebase) {
        throw new Error('Firebase Auth is not configured on this server.');
      }
      const [{ initializeApp }, authMod] = await Promise.all([
        import('https://www.gstatic.com/firebasejs/11.4.0/firebase-app.js'),
        import('https://www.gstatic.com/firebasejs/11.4.0/firebase-auth.js')
      ]);
      const app = initializeApp(cfgJson.firebase);
      const auth = authMod.getAuth(app);
      fbCtx = { auth, authMod };
      authMod.onAuthStateChanged(auth, refreshUserPanel);
    }

    signinForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      try {
        if (!fbCtx) await initFirebase();
        const email = document.getElementById('oa-email').value.trim();
        const pass = document.getElementById('oa-pass').value;
        await fbCtx.authMod.signInWithEmailAndPassword(fbCtx.auth, email, pass);
      } catch (err) {
        showStatus('err', err.message || 'Sign-in failed.');
      }
    });

    switchBtn.addEventListener('click', async () => {
      if (fbCtx) await fbCtx.authMod.signOut(fbCtx.auth);
    });

    approveBtn.addEventListener('click', async () => {
      if (!currentUser) return;
      if (!termsAlreadyAccepted && !termsCheck.checked) {
        showStatus('err', 'You must accept the Zero-Liability Agreement before authorizing.');
        return;
      }
      approveBtn.disabled = true;
      showStatus('ok', 'Authorizing MCP client...');
      try {
        const idToken = await currentUser.getIdToken(true);
        if (!termsAlreadyAccepted) {
          const accRes = await fetch('/api/terms/accept', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Authorization: 'Bearer ' + idToken
            },
            body: JSON.stringify({ accepted: true, terms_version: OAUTH_CTX.terms_version })
          });
          if (!accRes.ok) {
            const errJson = await accRes.json().catch(() => ({}));
            throw new Error(errJson.error || 'Failed to record terms acceptance.');
          }
          termsAlreadyAccepted = true;
        }
        const appRes = await fetch('/oauth/approve', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: 'Bearer ' + idToken
          },
          body: JSON.stringify(OAUTH_CTX)
        });
        const appJson = await appRes.json();
        if (!appRes.ok || !appJson.redirect_url) {
          throw new Error(appJson.error_description || appJson.error || 'Authorization failed.');
        }
        window.location.href = appJson.redirect_url;
      } catch (err) {
        approveBtn.disabled = false;
        showStatus('err', err.message || 'Authorization failed.');
      }
    });

    initFirebase().catch((err) => {
      showStatus('err', err.message || 'Failed to initialize authentication.');
    });
  </script>
</body>
</html>`;

  return new Response(html, {
    status: 200,
    headers: {
      'Content-Type': 'text/html; charset=utf-8',
      ...AUTH_HTML_SECURITY_HEADERS
    }
  });
}

export async function handleOAuthApprove(
  req: Request,
  store: RtiStore,
  auth: WorkerAuthContext,
  baseUrl: string,
  extraHeaders: Record<string, string> = {},
  oauthProvider?: OAuthHelpers
): Promise<Response> {
  if (auth.authMethod !== 'firebase') {
    return oauthJson(
      {
        error: 'access_denied',
        error_description: 'Interactive Firebase authentication is required to approve an OAuth client.'
      },
      403,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }

  const termsRec = await store.getTermsAcceptance(auth.uid, CURRENT_TERMS_VERSION);
  if (!termsRec) {
    return oauthJson(
      {
        error: 'terms_not_accepted',
        error_description:
          'You must accept the RTI Terms of Service and Zero-Liability Agreement before authorizing an MCP client.',
        code: 'terms_not_accepted',
        terms_version: CURRENT_TERMS_VERSION
      },
      403,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }

  const read = await readLimitedBody(req, MAX_OAUTH_BODY_BYTES);
  if (!read.ok) {
    return oauthJson(
      { error: 'invalid_request', error_description: `Request payload exceeds ${MAX_OAUTH_BODY_BYTES} byte limit.` },
      413,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }

  let body: Record<string, unknown>;
  try {
    body = JSON.parse(read.text) as Record<string, unknown>;
  } catch {
    return oauthJson(
      { error: 'invalid_request', error_description: 'Request body must be valid JSON.' },
      400,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }

  const clientId = typeof body.client_id === 'string' ? body.client_id.trim() : '';
  const redirectUri = typeof body.redirect_uri === 'string' ? body.redirect_uri.trim() : '';
  const codeChallenge = typeof body.code_challenge === 'string' ? body.code_challenge.trim() : '';
  const codeChallengeMethod =
    typeof body.code_challenge_method === 'string' ? body.code_challenge_method.trim() : 'S256';
  const scope = normalizeAndValidateScope(body.scope);
  const resource = typeof body.resource === 'string' && body.resource.trim() ? body.resource.trim() : null;
  const rawState = typeof body.state === 'string' ? body.state.trim() : '';
  if (rawState.length > MAX_OAUTH_STATE_LEN) {
    return oauthJson(
      { error: 'invalid_request', error_description: `state must not exceed ${MAX_OAUTH_STATE_LEN} characters.` },
      400,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }
  const state = rawState || null;

  if (!isValidPkceS256Challenge(codeChallenge) || codeChallengeMethod !== 'S256') {
    return oauthJson(
      { error: 'invalid_request', error_description: 'Valid 43-char base64url PKCE S256 code_challenge is required.' },
      400,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }
  if (!scope) {
    return oauthJson(
      { error: 'invalid_scope', error_description: 'Requested scope is not supported.' },
      400,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }
  if (!isValidResource(resource, baseUrl)) {
    return oauthJson(
      { error: 'invalid_target', error_description: 'Requested resource indicator does not match this MCP server.' },
      400,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }

  if (oauthProvider) {
    const client = await oauthProvider.lookupClient(clientId);
    if (!client) {
      return oauthJson(
        { error: 'invalid_client', error_description: 'Unknown client_id.' },
        400,
        { 'Cache-Control': 'no-store', ...extraHeaders },
        false
      );
    }
    if (!redirectUri || !matchesRegisteredRedirectUri(client.redirectUris, redirectUri)) {
      return oauthJson(
        { error: 'invalid_request', error_description: 'redirect_uri does not match registered client redirect URIs.' },
        400,
        { 'Cache-Control': 'no-store', ...extraHeaders },
        false
      );
    }
    const scopesArr = scope.split(/\s+/).filter(Boolean);
    const canonicalBase = baseUrl.replace(/\/+$/, '');
    // Never trust client-supplied issuer or arbitrary resource; pin both server-side (RFC 9207 / RFC 8707).
    const authReq: AuthRequest = {
      responseType: 'code',
      clientId,
      redirectUri,
      scope: scopesArr,
      state: state || '',
      codeChallenge,
      codeChallengeMethod: 'S256',
      resource: `${canonicalBase}/mcp`,
      issuer: canonicalBase
    };
    let redirectTo: string;
    try {
      const completed = await oauthProvider.completeAuthorization({
        request: authReq,
        userId: auth.uid,
        metadata: { label: auth.email || auth.uid },
        scope: scopesArr,
        props: {
          uid: auth.uid,
          tenantId: auth.tenantId,
          email: auth.email || null
        }
      });
      redirectTo = completed.redirectTo;
    } catch (err) {
      const errCode =
        err && typeof err === 'object' && 'code' in err && typeof (err as { code?: unknown }).code === 'string'
          ? (err as { code: string }).code
          : 'invalid_request';
      const errDesc =
        err && typeof err === 'object' && 'description' in err && typeof (err as { description?: unknown }).description === 'string'
          ? (err as { description: string }).description
          : err instanceof Error
            ? err.message
            : 'Unable to complete OAuth authorization.';
      return oauthJson(
        { error: errCode, error_description: errDesc },
        400,
        { 'Cache-Control': 'no-store', ...extraHeaders },
        false
      );
    }
    return oauthJson(
      { redirect_url: redirectTo },
      200,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }

  const client = await store.getOAuthClient(clientId);
  if (!client) {
    return oauthJson(
      { error: 'invalid_client', error_description: 'Unknown client_id.' },
      400,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }
  if (!redirectUri || !matchesRegisteredRedirectUri(client.redirect_uris, redirectUri)) {
    return oauthJson(
      { error: 'invalid_request', error_description: 'redirect_uri does not match registered client redirect URIs.' },
      400,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }

  const code = randomToken('rti_code_', 24);
  const codeHash = await sha256Hex(code);
  const now = Math.floor(Date.now() / 1000);

  await store.createOAuthCode({
    code_hash: codeHash,
    client_id: client.client_id,
    uid: auth.uid,
    tenant_id: auth.tenantId,
    redirect_uri: redirectUri,
    code_challenge: codeChallenge,
    code_challenge_method: 'S256',
    scope,
    resource,
    state,
    expires_at: now + AUTH_CODE_TTL_SEC,
    used_at: null,
    created_at: now
  });

  const redirect = new URL(redirectUri);
  redirect.searchParams.set('code', code);
  if (state) redirect.searchParams.set('state', state);

  return oauthJson(
    { redirect_url: redirect.toString() },
    200,
    { 'Cache-Control': 'no-store', ...extraHeaders },
    false
  );
}

async function issueTokenPair(
  store: RtiStore,
  base: Pick<OAuthTokenRecord, 'client_id' | 'uid' | 'tenant_id' | 'scope' | 'resource'>,
  now: number
): Promise<{ access_token: string; refresh_token: string }> {
  const accessToken = randomToken('rti_at_', 32);
  const refreshToken = randomToken('rti_rt_', 32);
  const [accessHash, refreshHash] = await Promise.all([sha256Hex(accessToken), sha256Hex(refreshToken)]);
  await Promise.all([
    store.createOAuthToken({
      token_hash: accessHash,
      token_type: 'access',
      client_id: base.client_id,
      uid: base.uid,
      tenant_id: base.tenant_id,
      scope: base.scope,
      resource: base.resource,
      expires_at: now + ACCESS_TOKEN_TTL_SEC,
      revoked_at: null,
      created_at: now
    }),
    store.createOAuthToken({
      token_hash: refreshHash,
      token_type: 'refresh',
      client_id: base.client_id,
      uid: base.uid,
      tenant_id: base.tenant_id,
      scope: base.scope,
      resource: base.resource,
      expires_at: now + REFRESH_TOKEN_TTL_SEC,
      revoked_at: null,
      created_at: now
    })
  ]);
  return { access_token: accessToken, refresh_token: refreshToken };
}

export async function handleOAuthToken(req: Request, store: RtiStore): Promise<Response> {
  const parsed = await parseTokenRequestBody(req);
  if (!parsed.ok) return parsed.response;
  const params = parsed.params;
  const grantType = (params.grant_type || '').trim();
  const now = Math.floor(Date.now() / 1000);

  if (grantType === 'authorization_code') {
    const code = (params.code || '').trim();
    const codeVerifier = (params.code_verifier || '').trim();
    const clientId = (params.client_id || '').trim();
    const redirectUri = (params.redirect_uri || '').trim();

    if (!code || !codeVerifier || !clientId || !redirectUri) {
      return oauthError(
        'invalid_request',
        'authorization_code grant requires code, code_verifier, client_id, and redirect_uri.'
      );
    }

    const client = await store.getOAuthClient(clientId);
    if (!client || !client.grant_types.includes('authorization_code')) {
      return oauthError('unauthorized_client', 'Client is not registered for authorization_code grant.');
    }

    const codeRec = await store.consumeOAuthCode(await sha256Hex(code));
    if (!codeRec) {
      return oauthError('invalid_grant', 'Authorization code is invalid, expired, or already used.');
    }
    if (codeRec.client_id !== clientId || codeRec.redirect_uri !== redirectUri) {
      return oauthError('invalid_grant', 'client_id or redirect_uri does not match authorization request.');
    }

    const computedChallenge = await sha256Base64Url(codeVerifier);
    if (!(await timingSafeEqualStr(computedChallenge, codeRec.code_challenge))) {
      return oauthError('invalid_grant', 'PKCE code_verifier verification failed.');
    }

    const termsRec = await store.getTermsAcceptance(codeRec.uid, CURRENT_TERMS_VERSION);
    if (!termsRec) {
      return oauthError('invalid_grant', 'User has not accepted the required Terms & Zero-Liability Agreement.', 403, {
        code: 'terms_not_accepted',
        terms_version: CURRENT_TERMS_VERSION
      });
    }

    const pair = await issueTokenPair(store, codeRec, now);
    return oauthJson(
      {
        access_token: pair.access_token,
        token_type: 'Bearer',
        expires_in: ACCESS_TOKEN_TTL_SEC,
        refresh_token: pair.refresh_token,
        scope: codeRec.scope
      },
      200,
      { 'Cache-Control': 'no-store', Pragma: 'no-cache' }
    );
  }

  if (grantType === 'refresh_token') {
    const refreshToken = (params.refresh_token || '').trim();
    const clientId = (params.client_id || '').trim();
    if (!refreshToken || !clientId) {
      return oauthError('invalid_request', 'refresh_token grant requires refresh_token and client_id.');
    }

    const client = await store.getOAuthClient(clientId);
    if (!client || !client.grant_types.includes('refresh_token')) {
      return oauthError('unauthorized_client', 'Client is not registered for refresh_token grant.');
    }

    const refreshHash = await sha256Hex(refreshToken);
    // Atomically revoke & claim the refresh token first so concurrent requests race safely (only one wins).
    const tokenRec = await store.consumeRefreshToken(refreshHash, clientId);
    if (!tokenRec) {
      return oauthError('invalid_grant', 'Refresh token is invalid, expired, or already used.');
    }

    const termsRec = await store.getTermsAcceptance(tokenRec.uid, CURRENT_TERMS_VERSION);
    if (!termsRec) {
      return oauthError('invalid_grant', 'User has not accepted the required Terms & Zero-Liability Agreement.', 403, {
        code: 'terms_not_accepted',
        terms_version: CURRENT_TERMS_VERSION
      });
    }

    const pair = await issueTokenPair(store, tokenRec, now);
    return oauthJson(
      {
        access_token: pair.access_token,
        token_type: 'Bearer',
        expires_in: ACCESS_TOKEN_TTL_SEC,
        refresh_token: pair.refresh_token,
        scope: tokenRec.scope
      },
      200,
      { 'Cache-Control': 'no-store', Pragma: 'no-cache' }
    );
  }

  return oauthError('unsupported_grant_type', 'Only authorization_code and refresh_token grant types are supported.');
}

export async function handleOAuthRevoke(req: Request, store: RtiStore): Promise<Response> {
  const parsed = await parseTokenRequestBody(req);
  if (!parsed.ok) return parsed.response;
  const token = (parsed.params.token || '').trim();
  if (token) {
    await store.revokeOAuthToken(await sha256Hex(token));
  }
  return oauthJson({}, 200, { 'Cache-Control': 'no-store' });
}

export async function handleOAuthRevokeAll(
  store: RtiStore,
  auth: WorkerAuthContext,
  oauthProvider: OAuthHelpers | undefined,
  extraHeaders: Record<string, string> = {}
): Promise<Response> {
  if (auth.authMethod !== 'firebase') {
    return oauthJson(
      {
        error: 'access_denied',
        error_description: 'Interactive Firebase authentication is required to revoke all OAuth grants.'
      },
      403,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }
  const d1Revoked = await store.revokeAllOAuthTokensForUser(auth.uid);
  if (!oauthProvider) {
    return oauthJson(
      { ok: true, revoked: d1Revoked, failed: 0, has_more: false },
      200,
      { 'Cache-Control': 'no-store', ...extraHeaders },
      false
    );
  }
  const maxGrantsPerRequest = 100;
  let kvRevoked = 0;
  let failed = 0;
  let processed = 0;
  let cursor: string | undefined;
  do {
    const pageLimit = Math.min(25, maxGrantsPerRequest - processed);
    const page = await oauthProvider.listUserGrants(auth.uid, { limit: pageLimit, cursor });
    const results = await Promise.allSettled(
      page.items.map((grant) => oauthProvider.revokeGrant(grant.id, auth.uid))
    );
    for (const r of results) {
      if (r.status === 'fulfilled') kvRevoked += 1;
      else failed += 1;
    }
    processed += page.items.length;
    cursor = page.cursor;
  } while (cursor && processed < maxGrantsPerRequest);
  return oauthJson(
    { ok: failed === 0, revoked: kvRevoked + d1Revoked, failed, has_more: Boolean(cursor) },
    200,
    { 'Cache-Control': 'no-store', ...extraHeaders },
    false
  );
}
