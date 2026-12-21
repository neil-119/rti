import {
  clearFirebaseJwksCacheForTest,
  timingSafeEqualStr,
  verifyFirebaseIdToken
} from '@rti/core';
import type { AuthContext } from '@rti/protocol';
import type { Context } from 'hono';
import type { RtiDatabase } from './db.js';

export type { AuthContext };
export { timingSafeEqualStr, verifyFirebaseIdToken };

export function isTestAuthEnabled(): boolean {
  return process.env.RTI_ALLOW_TEST_AUTH === 'true';
}

function extractBearerToken(req: Request, url: URL, allowQueryToken = false): string {
  const authHeader = (req.headers.get('authorization') || '').trim();
  if (authHeader.toLowerCase().startsWith('bearer ')) {
    return authHeader.slice(7).trim();
  }
  if (allowQueryToken) {
    const queryToken = (url.searchParams.get('token') || '').trim();
    if (queryToken) return queryToken;
  }
  return '';
}

function sanitizeTenantHeader(req: Request): string {
  return (req.headers.get('x-rti-tenant-id') || '').trim();
}

export async function resolveAuthContext(
  req: Request,
  db: RtiDatabase,
  options: { allowQueryToken?: boolean } = {}
): Promise<AuthContext | null> {
  const url = new URL(req.url);
  const requestedTenant = sanitizeTenantHeader(req);
  const bearer = extractBearerToken(req, url, options.allowQueryToken === true);

  const apiKey = (process.env.RTI_API_KEY || '').trim();
  if (apiKey.length > 0 && bearer.length > 0 && (await timingSafeEqualStr(bearer, apiKey))) {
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
  c: Context,
  db: RtiDatabase,
  options: { allowQueryToken?: boolean } = {}
): Promise<AuthContext | Response> {
  const auth = await resolveAuthContext(c.req.raw, db, options);
  if (!auth) {
    return c.json(
      {
        error:
          'Unauthorized: valid Authorization Bearer token (or explicit RTI_ALLOW_TEST_AUTH=true in local dev) required'
      },
      401
    );
  }
  return auth;
}

export function clearJwksCacheForTest(): void {
  clearFirebaseJwksCacheForTest();
}
