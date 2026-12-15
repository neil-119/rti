import crypto from 'node:crypto';
import type { Request, Response } from 'express';
import type { AuthContext } from '@rti/protocol';
import type { RtiDatabase } from './db.js';

export type { AuthContext };

const FIREBASE_JWKS_URL =
  'https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com';

type JwkWithKid = crypto.JsonWebKey & { kid?: string; alg?: string; use?: string };

let cachedJwks: { keys: JwkWithKid[]; expiresAt: number } | null = null;

export function isTestAuthEnabled(): boolean {
  return process.env.RTI_ALLOW_TEST_AUTH === 'true';
}

export function timingSafeEqualStr(a: string, b: string): boolean {
  const ha = crypto.createHash('sha256').update(a, 'utf8').digest();
  const hb = crypto.createHash('sha256').update(b, 'utf8').digest();
  return crypto.timingSafeEqual(ha, hb);
}

async function fetchFirebaseJwks(forceRefresh = false): Promise<JwkWithKid[]> {
  const now = Date.now();
  if (!forceRefresh && cachedJwks && cachedJwks.expiresAt > now) {
    return cachedJwks.keys;
  }
  const res = await fetch(FIREBASE_JWKS_URL);
  if (!res.ok) {
    throw new Error(`Failed to fetch Firebase JWKS (${res.status})`);
  }
  const data = (await res.json()) as { keys?: JwkWithKid[] };
  const keys = Array.isArray(data.keys) ? data.keys : [];
  cachedJwks = { keys, expiresAt: now + 3_600_000 };
  return keys;
}

function decodeBase64UrlJson<T>(segment: string): T {
  const raw = Buffer.from(segment, 'base64url').toString('utf8');
  return JSON.parse(raw) as T;
}

export async function verifyFirebaseIdToken(
  token: string,
  projectId: string,
  jwksOverride?: JwkWithKid[]
): Promise<{ uid: string } | null> {
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  try {
    const header = decodeBase64UrlJson<{ alg?: string; kid?: string }>(parts[0]);
    const payload = decodeBase64UrlJson<{
      aud?: string;
      iss?: string;
      sub?: string;
      exp?: number;
      iat?: number;
    }>(parts[1]);

    if (header.alg !== 'RS256' || !header.kid) return null;
    const nowSec = Math.floor(Date.now() / 1000);
    if (payload.aud !== projectId) return null;
    if (payload.iss !== `https://securetoken.google.com/${projectId}`) return null;
    if (!payload.sub || typeof payload.sub !== 'string' || payload.sub.length > 128) return null;
    if (typeof payload.exp !== 'number' || payload.exp <= nowSec) return null;
    if (typeof payload.iat !== 'number' || payload.iat > nowSec + 300) return null;

    let keys = jwksOverride ?? (await fetchFirebaseJwks(false));
    let jwk = keys.find((k) => k.kid === header.kid);
    if (!jwk && !jwksOverride) {
      keys = await fetchFirebaseJwks(true);
      jwk = keys.find((k) => k.kid === header.kid);
    }
    if (!jwk) return null;

    const pubKey = crypto.createPublicKey({ key: jwk, format: 'jwk' });
    const sig = Buffer.from(parts[2], 'base64url');
    const valid = crypto.verify('RSA-SHA256', Buffer.from(`${parts[0]}.${parts[1]}`, 'utf8'), pubKey, sig);
    return valid ? { uid: payload.sub } : null;
  } catch {
    return null;
  }
}

function extractBearerToken(req: Request, allowQueryToken = false): string {
  const authHeader = (req.headers.authorization || '').trim();
  if (authHeader.toLowerCase().startsWith('bearer ')) {
    return authHeader.slice(7).trim();
  }
  if (allowQueryToken && typeof req.query.token === 'string' && req.query.token.trim()) {
    return req.query.token.trim();
  }
  return '';
}

function sanitizeTenantHeader(req: Request): string {
  const raw = typeof req.headers['x-rti-tenant-id'] === 'string' ? req.headers['x-rti-tenant-id'].trim() : '';
  return raw || '';
}

export async function resolveAuthContext(
  req: Request,
  db: RtiDatabase,
  options: { allowQueryToken?: boolean } = {}
): Promise<AuthContext | null> {
  const requestedTenant = sanitizeTenantHeader(req);
  const bearer = extractBearerToken(req, options.allowQueryToken === true);

  const apiKey = (process.env.RTI_API_KEY || '').trim();
  if (apiKey.length > 0 && bearer.length > 0 && timingSafeEqualStr(bearer, apiKey)) {
    const tenantId = requestedTenant || 'default-tenant';
    db.ensureTenantMembership('api-key-user', tenantId, 'API Key Workspace');
    return { uid: 'api-key-user', tenantId, role: 'owner', isTestAuth: false };
  }

  if (isTestAuthEnabled()) {
    let uid = 'local-user';
    if (bearer.startsWith('test-token:')) {
      uid = bearer.slice('test-token:'.length).trim() || 'local-user';
    } else if (bearer && bearer.length <= 64) {
      uid = bearer;
    }
    const tenantId = requestedTenant || 'default-tenant';
    db.ensureTenantMembership(uid, tenantId);
    return { uid, tenantId, role: 'owner', isTestAuth: true };
  }

  if (!bearer) {
    return null;
  }

  const firebaseProjectId = (process.env.RTI_FIREBASE_PROJECT_ID || '').trim();
  if (firebaseProjectId) {
    const verified = await verifyFirebaseIdToken(bearer, firebaseProjectId);
    if (verified) {
      const defaultTenant = `user:${verified.uid}`;
      db.ensureTenantMembership(verified.uid, defaultTenant, 'Personal Studio');
      // Only honor an explicit x-rti-tenant-id if the user ALREADY holds membership in that tenant.
      if (requestedTenant && requestedTenant !== defaultTenant) {
        const membership = db.getMembership(verified.uid, requestedTenant);
        if (membership) {
          return {
            uid: verified.uid,
            tenantId: requestedTenant,
            role: membership.role === 'owner' ? 'owner' : 'member',
            isTestAuth: false
          };
        }
      }
      return { uid: verified.uid, tenantId: defaultTenant, role: 'owner', isTestAuth: false };
    }
  }

  return null;
}

export async function requireAuth(
  req: Request,
  res: Response,
  db: RtiDatabase,
  options: { allowQueryToken?: boolean } = {}
): Promise<AuthContext | null> {
  const auth = await resolveAuthContext(req, db, options);
  if (!auth) {
    res.status(401).json({
      error:
        'Unauthorized: valid Authorization Bearer token (or explicit RTI_ALLOW_TEST_AUTH=true in local dev) required'
    });
    return null;
  }
  return auth;
}

export function clearJwksCacheForTest(): void {
  cachedJwks = null;
}
