import type { Request } from 'express';

export function getBaseUrl(req: Request): string {
  const publicBase = (process.env.RTI_PUBLIC_BASE_URL || '').trim().replace(/\/+$/, '');
  if (publicBase) {
    return publicBase;
  }
  const proto = (req.headers['x-forwarded-proto'] as string) || req.protocol || 'http';
  const defaultHost = `${process.env.HOST && process.env.HOST !== '0.0.0.0' ? process.env.HOST : 'localhost'}:${process.env.PORT || 8081}`;
  const host = req.headers['x-forwarded-host'] || req.headers.host || defaultHost;
  return `${proto}://${host}`;
}
