export const FIREBASE_JWKS_URL =
  'https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com';

export type FirebaseJwkEntry = JsonWebKey & {
  kid?: string;
  kty?: string;
  use?: string;
  alg?: string;
};

let cachedJwks: { keys: FirebaseJwkEntry[]; expiresAt: number } | null = null;
let inFlightJwksFetch: Promise<FirebaseJwkEntry[]> | null = null;
let lastJwksForceRefreshMs = 0;
let jwksForceRefreshCooldownMs = 60_000;

export function clearFirebaseJwksCacheForTest(): void {
  cachedJwks = null;
  inFlightJwksFetch = null;
  lastJwksForceRefreshMs = 0;
}

export function setJwksForceRefreshCooldownForTest(ms: number): void {
  jwksForceRefreshCooldownMs = Math.max(0, ms);
}

function bytesToHex(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, '0');
  }
  return out;
}

function bytesToBase64Url(bytes: Uint8Array): string {
  let bin = '';
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

export function base64UrlToBytes(input: string): Uint8Array {
  const padded = input.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (input.length % 4)) % 4);
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export async function sha256Hex(input: string): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', new TextEncoder().encode(input));
  return bytesToHex(new Uint8Array(digest));
}

export async function sha256Base64Url(input: string): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', new TextEncoder().encode(input));
  return bytesToBase64Url(new Uint8Array(digest));
}

export async function timingSafeEqualStr(a: string, b: string): Promise<boolean> {
  const enc = new TextEncoder();
  const [ha, hb] = await Promise.all([
    globalThis.crypto.subtle.digest('SHA-256', enc.encode(a)),
    globalThis.crypto.subtle.digest('SHA-256', enc.encode(b))
  ]);
  const ba = new Uint8Array(ha);
  const bb = new Uint8Array(hb);
  let diff = 0;
  for (let i = 0; i < ba.length; i++) {
    diff |= ba[i] ^ bb[i];
  }
  return diff === 0;
}

function parseMaxAgeMs(cacheControl: string | null): number {
  if (!cacheControl) return 3_600_000;
  const match = cacheControl.match(/max-age=(\d+)/i);
  if (!match) return 3_600_000;
  const secs = Number(match[1]);
  if (!Number.isFinite(secs)) return 3_600_000;
  return Math.min(3_600_000, Math.max(60_000, secs * 1000));
}

async function getFirebaseJwks(forceRefresh = false): Promise<FirebaseJwkEntry[]> {
  const now = Date.now();
  if (!forceRefresh && cachedJwks && cachedJwks.expiresAt > now) {
    return cachedJwks.keys;
  }
  if (forceRefresh && cachedJwks && now - lastJwksForceRefreshMs < jwksForceRefreshCooldownMs) {
    return cachedJwks.keys;
  }
  if (inFlightJwksFetch) {
    return inFlightJwksFetch;
  }
  if (forceRefresh) {
    lastJwksForceRefreshMs = now;
  }

  inFlightJwksFetch = (async () => {
    const res = await fetch(FIREBASE_JWKS_URL);
    if (!res.ok) throw new Error(`Failed to fetch Firebase JWKS (${res.status})`);
    const ttlMs = parseMaxAgeMs(res.headers.get('cache-control'));
    const data = (await res.json()) as { keys?: FirebaseJwkEntry[] };
    const keys = (Array.isArray(data.keys) ? data.keys : []).filter(
      (k) =>
        typeof k.kid === 'string' &&
        k.kid.length > 0 &&
        k.kty === 'RSA' &&
        (!k.use || k.use === 'sig') &&
        (!k.alg || k.alg === 'RS256')
    );
    cachedJwks = { keys, expiresAt: Date.now() + ttlMs };
    return keys;
  })();

  try {
    return await inFlightJwksFetch;
  } finally {
    inFlightJwksFetch = null;
  }
}

export async function verifyFirebaseIdToken(
  token: string,
  projectId: string,
  jwksOverride?: FirebaseJwkEntry[]
): Promise<{ uid: string; email?: string } | null> {
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  try {
    const decoder = new TextDecoder();
    const header = JSON.parse(decoder.decode(base64UrlToBytes(parts[0]))) as {
      alg?: unknown;
      kid?: unknown;
    };
    const payload = JSON.parse(decoder.decode(base64UrlToBytes(parts[1]))) as {
      aud?: unknown;
      iss?: unknown;
      sub?: unknown;
      email?: unknown;
      exp?: unknown;
      iat?: unknown;
      auth_time?: unknown;
    };
    if (
      header.alg !== 'RS256' ||
      typeof header.kid !== 'string' ||
      header.kid.length === 0 ||
      header.kid.length > 128
    ) {
      return null;
    }
    const nowSec = Math.floor(Date.now() / 1000);
    if (payload.aud !== projectId) return null;
    if (payload.iss !== `https://securetoken.google.com/${projectId}`) return null;
    if (!payload.sub || typeof payload.sub !== 'string' || payload.sub.length > 128) return null;
    if (typeof payload.exp !== 'number' || payload.exp <= nowSec) return null;
    if (
      typeof payload.iat !== 'number' ||
      payload.iat < 0 ||
      payload.iat > nowSec + 300 ||
      payload.iat >= payload.exp
    ) {
      return null;
    }
    if (
      payload.auth_time !== undefined &&
      (typeof payload.auth_time !== 'number' || payload.auth_time > nowSec + 300)
    ) {
      return null;
    }

    let keys = jwksOverride ?? (await getFirebaseJwks(false));
    let jwk = keys.find((k) => k.kid === header.kid);
    if (!jwk && !jwksOverride) {
      keys = await getFirebaseJwks(true);
      jwk = keys.find((k) => k.kid === header.kid);
    }
    if (!jwk) return null;

    const key = await globalThis.crypto.subtle.importKey(
      'jwk',
      jwk,
      { name: 'RSASSA-PKCS1-v1_5', hash: 'SHA-256' },
      false,
      ['verify']
    );
    const sig = base64UrlToBytes(parts[2]);
    const signingInput = new TextEncoder().encode(`${parts[0]}.${parts[1]}`);
    const valid = await globalThis.crypto.subtle.verify(
      'RSASSA-PKCS1-v1_5',
      key,
      sig as unknown as BufferSource,
      signingInput as unknown as BufferSource
    );
    if (!valid) return null;
    const email = typeof payload.email === 'string' && payload.email.trim() ? payload.email.trim() : undefined;
    return { uid: payload.sub, email };
  } catch {
    return null;
  }
}
