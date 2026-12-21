import { getRequestBaseUrl } from '@rti/core';

export function getBaseUrl(req: Request): string {
  const publicBase = (process.env.RTI_PUBLIC_BASE_URL || '').trim().replace(/\/+$/, '');
  if (publicBase) {
    return publicBase;
  }
  return getRequestBaseUrl(req);
}
