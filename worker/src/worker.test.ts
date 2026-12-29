import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import test from 'node:test';
import { sha256Hex } from './auth_utils.ts';
import {
  clearWorkerJwksCacheForTest,
  handleRequest,
  setJwksForceRefreshCooldownForTest
} from './index.ts';
import { MemoryRtiStore } from './store.ts';
import { CURRENT_TERMS_VERSION } from './terms.ts';
import type { Env } from './types.ts';

const testEnv: Env = {
  RTI_ALLOW_TEST_AUTH: 'true',
  RTI_PUBLIC_BASE_URL: 'https://mcp.rti.example'
};

async function setupFirebaseMock(projectId: string, uid: string, email: string) {
  const kp = await crypto.webcrypto.subtle.generateKey(
    { name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' },
    true,
    ['sign', 'verify']
  );
  const kid = `kid-${uid}`;
  const pubJwk = (await crypto.webcrypto.subtle.exportKey('jwk', kp.publicKey)) as JsonWebKey & { kid?: string };
  pubJwk.kid = kid;
  const nowSec = Math.floor(Date.now() / 1000);
  const b64u = (v: unknown) => Buffer.from(JSON.stringify(v)).toString('base64url');
  const unsigned = `${b64u({ alg: 'RS256', kid })}.${b64u({
    aud: projectId,
    iss: `https://securetoken.google.com/${projectId}`,
    sub: uid,
    email,
    iat: nowSec - 5,
    exp: nowSec + 600
  })}`;
  const sigBuf = await crypto.webcrypto.subtle.sign(
    'RSASSA-PKCS1-v1_5',
    kp.privateKey,
    new TextEncoder().encode(unsigned)
  );
  const jwt = `${unsigned}.${Buffer.from(sigBuf).toString('base64url')}`;
  const origFetch = globalThis.fetch;
  clearWorkerJwksCacheForTest();
  globalThis.fetch = (async (input: string | URL | Request) => {
    const target = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (target.includes('securetoken@system.gserviceaccount.com')) {
      return new Response(JSON.stringify({ keys: [pubJwk] }), { status: 200 });
    }
    throw new Error(`Unexpected fetch in test: ${target}`);
  }) as typeof fetch;

  return {
    jwt,
    env: {
      RTI_ALLOW_TEST_AUTH: 'false',
      RTI_FIREBASE_PROJECT_ID: projectId,
      RTI_PUBLIC_BASE_URL: 'https://mcp.rti.example'
    } satisfies Env,
    restore: () => {
      globalThis.fetch = origFetch;
      clearWorkerJwksCacheForTest();
    }
  };
}

test('healthz reports auth-directory-only with zero websockets and removed routes return 404', async () => {
  const store = new MemoryRtiStore();
  const res = await handleRequest(new Request('https://mcp.rti.example/healthz'), testEnv, store);
  assert.equal(res.status, 200);
  const json = (await res.json()) as Record<string, unknown>;
  assert.equal(json.status, 'ok');
  assert.equal(json.mode, 'auth-directory-only');
  assert.equal(json.websockets, false);
  assert.equal(json.signaling, 'none');

  for (const removed of [
    '/mcp',
    '/oauth/register',
    '/oauth/token',
    '/oauth/authorize',
    '/.well-known/oauth-protected-resource',
    '/takes',
    '/signal/ws',
    '/runners/r1/ws',
    '/runners/r1/inbox'
  ]) {
    const r = await handleRequest(
      new Request(`https://mcp.rti.example${removed}`, {
        method: removed === '/mcp' || removed.startsWith('/oauth/') ? 'POST' : 'GET'
      }),
      testEnv,
      store
    );
    assert.equal(r.status, 404, `expected 404 for ${removed}`);
  }
});

test('auth: fails closed on arbitrary Bearer tokens and enforces Terms acceptance', async () => {
  const store = new MemoryRtiStore();
  const fb = await setupFirebaseMock('rti-proj-1', 'uid-1', 'user@rti.example');
  try {
    const forged = await handleRequest(
      new Request('https://mcp.rti.example/runners', {
        headers: { Authorization: 'Bearer forged-arbitrary-token' }
      }),
      fb.env,
      store
    );
    assert.equal(forged.status, 401);

    const beforeTerms = await handleRequest(
      new Request('https://mcp.rti.example/runners', {
        headers: { Authorization: `Bearer ${fb.jwt}` }
      }),
      fb.env,
      store
    );
    assert.equal(beforeTerms.status, 403);
    assert.equal(((await beforeTerms.json()) as { code: string }).code, 'terms_not_accepted');

    const acc = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${fb.jwt}`,
          'Content-Type': 'application/json',
          Origin: 'http://localhost:3000'
        },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      fb.env,
      store
    );
    assert.equal(acc.status, 200);
    assert.equal(acc.headers.get('Access-Control-Allow-Origin'), null);

    const afterTerms = await handleRequest(
      new Request('https://mcp.rti.example/runners', {
        headers: { Authorization: `Bearer ${fb.jwt}` }
      }),
      fb.env,
      store
    );
    assert.equal(afterTerms.status, 200);
  } finally {
    fb.restore();
    setJwksForceRefreshCooldownForTest(60_000);
  }
});

test('runner directory CRUD enforces safetensors-only inventory and tenant isolation', async () => {
  const store = new MemoryRtiStore();

  const badReg = await handleRequest(
    new Request('https://mcp.rti.example/runners/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' },
      body: JSON.stringify({ id: 'r1', name: 'Bad', inventory: [{ model_id: 'unsafe.ckpt' }] })
    }),
    testEnv,
    store
  );
  assert.equal(badReg.status, 400);

  const okReg = await handleRequest(
    new Request('https://mcp.rti.example/runners/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' },
      body: JSON.stringify({
        id: 'r1',
        name: 'Spark Head',
        capabilities: { lan_url: 'http://192.168.90.174:8787' },
        inventory: [{ model_id: 'ace-music-v1-flash.safetensors' }]
      })
    }),
    testEnv,
    store
  );
  assert.equal(okReg.status, 201);

  const listJson = (await (
    await handleRequest(
      new Request('https://mcp.rti.example/runners', {
        headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' }
      }),
      testEnv,
      store
    )
  ).json()) as { runners: Array<{ id: string; capabilities: { lan_url?: string } }> };
  assert.equal(listJson.runners[0].capabilities.lan_url, 'http://192.168.90.174:8787');

  const crossReg = await handleRequest(
    new Request('https://mcp.rti.example/runners/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer b', 'x-rti-tenant-id': 't2' },
      body: JSON.stringify({ id: 'r1', name: 'Hijack' })
    }),
    testEnv,
    store
  );
  assert.equal(crossReg.status, 403);

  const delRes = await handleRequest(
    new Request('https://mcp.rti.example/runners/r1', {
      method: 'DELETE',
      headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' }
    }),
    testEnv,
    store
  );
  assert.equal(delRes.status, 200);
  assert.equal(await store.getRunner('r1', 't1'), null);
});

test('Runner PKCE login mints encrypted code and exchanges once', async () => {
  const store = new MemoryRtiStore();
  const fb = await setupFirebaseMock('rti-proj-runner', 'uid-runner-1', 'runner@rti.example');
  try {
    await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      fb.env,
      store
    );

    const verifier = 'runner-pkce-verifier-0123456789abcdef';
    const challenge = crypto.createHash('sha256').update(verifier).digest('base64url');

    const codeRes = await handleRequest(
      new Request('https://mcp.rti.example/auth/runner-code', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ code_challenge: challenge, state: 'st_r1', refresh_token: 'fb-refresh-xyz' })
      }),
      fb.env,
      store
    );
    assert.equal(codeRes.status, 200);
    const { code } = (await codeRes.json()) as { code: string };
    assert.ok(code.startsWith('rti_rc_'));

    const rawMap = (store as unknown as { runnerAuthCodes: Map<string, { id_token: string; refresh_token: string }> }).runnerAuthCodes;
    const stored = rawMap.get(await sha256Hex(code));
    assert.ok(stored && stored.id_token.startsWith('v1:') && stored.refresh_token.startsWith('v1:'));

    const exRes = await handleRequest(
      new Request('https://mcp.rti.example/auth/runner-exchange', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code, code_verifier: verifier, state: 'st_r1' })
      }),
      fb.env,
      store
    );
    assert.equal(exRes.status, 200);
    const exJson = (await exRes.json()) as { id_token: string; refresh_token: string; user_uid: string };
    assert.equal(exJson.id_token, fb.jwt);
    assert.equal(exJson.refresh_token, 'fb-refresh-xyz');
    assert.equal(exJson.user_uid, 'uid-runner-1');

    const replay = await handleRequest(
      new Request('https://mcp.rti.example/auth/runner-exchange', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code, code_verifier: verifier, state: 'st_r1' })
      }),
      fb.env,
      store
    );
    assert.equal(replay.status, 401);
  } finally {
    fb.restore();
  }
});
