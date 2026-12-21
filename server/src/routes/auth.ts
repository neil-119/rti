import type { Hono } from 'hono';
import { isTestAuthEnabled, requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';

export function registerAuthRoutes(app: Hono, db: RtiDatabase): void {
  app.get('/auth/session', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const memberships = db.ensureUserSession(auth.uid, auth.tenantId);
    return c.json({ uid: auth.uid, memberships });
  });

  app.get('/login', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;

    const rawCallback = (c.req.query('runner_callback') || '').trim();
    const codeChallenge = c.req.query('code_challenge') || '';
    const state = c.req.query('state') || '';

    // Strictly allowlist loopback / Tauri runner callbacks to prevent open-redirect & javascript: XSS
    let safeCallback = '';
    if (rawCallback) {
      try {
        const parsed = new URL(rawCallback);
        const isAllowedLoopback =
          parsed.protocol === 'http:' &&
          (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]');
        const isAllowedTauri = parsed.protocol === 'tauri:';
        if (isAllowedLoopback || isAllowedTauri) {
          safeCallback = parsed.toString();
        }
      } catch {
        safeCallback = '';
      }
    }

    const code = db.createRunnerCode(auth.tenantId, auth.uid, codeChallenge || undefined, state || undefined);
    const redirectUrl = safeCallback
      ? `${safeCallback}${safeCallback.includes('?') ? '&' : '?'}code=${encodeURIComponent(code)}&state=${encodeURIComponent(state)}`
      : '';
    const escHtml = (s: string) =>
      s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    const safeJsonScript = (v: unknown) =>
      JSON.stringify(v).replace(/</g, '\\u003c').replace(/>/g, '\\u003e').replace(/&/g, '\\u0026');

    return c.html(`<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>RTI Runner Authentication</title>
  <style>
    body { background:#0c0e14; color:#f3f4f6; font-family:Inter, sans-serif; display:flex; align-items:center; justify-content:center; height:100vh; margin:0; }
    .box { background:#141824; border:1px solid #262d42; padding:28px; border-radius:14px; max-width:440px; text-align:center; }
    a.btn { display:inline-block; margin-top:16px; background:#6366f1; color:#fff; padding:10px 18px; border-radius:8px; text-decoration:none; font-weight:600; }
  </style>
</head>
<body>
  <div class="box">
    <h2 style="margin-top:0">Authorize Local GPU Runner</h2>
    <p style="color:#9ca3af;font-size:14px;">Connect your local Tauri GPU Runner to the RTI Control-Plane.</p>
    ${
      redirectUrl
        ? `<a id="authBtn" class="btn" href="${escHtml(redirectUrl)}">Approve &amp; Connect Runner</a>
           <script>setTimeout(() => { window.location.href = ${safeJsonScript(redirectUrl)}; }, 250);</script>`
        : `<p>Authorization Code: <code>${escHtml(code)}</code></p>`
    }
  </div>
</body>
</html>`);
  });

  app.post('/auth/runner-code', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
    const codeChallenge = typeof body.code_challenge === 'string' ? body.code_challenge : undefined;
    const state = typeof body.state === 'string' ? body.state : undefined;
    const code = db.createRunnerCode(auth.tenantId, auth.uid, codeChallenge, state);
    return c.json({ code });
  });

  app.post('/auth/token', async (c) => {
    if (!isTestAuthEnabled()) {
      return c.json(
        {
          error: 'Test token issuance is disabled. Set RTI_ALLOW_TEST_AUTH=true only in isolated local development.'
        },
        403
      );
    }
    const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
    const refreshToken = String(body.refresh_token || '');
    let uid = 'local-user';
    if (refreshToken.startsWith('refresh-token:')) {
      uid = refreshToken.slice('refresh-token:'.length).trim() || 'local-user';
    } else if (refreshToken) {
      uid = refreshToken;
    }
    return c.json({
      access_token: `test-token:${uid}`,
      expires_in: '3600',
      token_type: 'Bearer',
      refresh_token: refreshToken || `refresh-token:${uid}`,
      id_token: `test-token:${uid}`,
      user_id: uid,
      project_id: 'rti-local'
    });
  });

  app.post('/auth/runner-exchange', async (c) => {
    if (!isTestAuthEnabled()) {
      return c.json(
        {
          error:
            'Test runner code exchange is disabled unless RTI_ALLOW_TEST_AUTH=true in isolated local development.'
        },
        403
      );
    }
    const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
    const code = String(body.code || '');
    const codeVerifier = typeof body.code_verifier === 'string' ? body.code_verifier : undefined;
    const state = typeof body.state === 'string' ? body.state : undefined;
    const exchanged = db.exchangeRunnerCode(code, codeVerifier, state);
    if (!exchanged) {
      return c.json({ error: 'Invalid or expired runner authorization code' }, 400);
    }
    return c.json({
      id_token: `test-token:${exchanged.firebase_uid}`,
      refresh_token: `refresh-token:${exchanged.firebase_uid}`,
      user_uid: exchanged.firebase_uid,
      tenant_id: exchanged.tenant_id
    });
  });
}
