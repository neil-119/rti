import { sha256Base64Url, sha256Hex, timingSafeEqualStr } from '@rti/core';

export { sha256Base64Url, sha256Hex, timingSafeEqualStr };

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
        response: new Response(JSON.stringify({ error: `Request payload exceeds ${maxBytes} byte limit.` }), {
          status: 413,
          headers: { 'Content-Type': 'application/json; charset=utf-8' }
        })
      };
    }
  }
  const buf = await req.arrayBuffer();
  if (buf.byteLength > maxBytes) {
    return {
      ok: false,
      response: new Response(JSON.stringify({ error: `Request payload exceeds ${maxBytes} byte limit.` }), {
        status: 413,
        headers: { 'Content-Type': 'application/json; charset=utf-8' }
      })
    };
  }
  return { ok: true, text: new TextDecoder().decode(buf) };
}
