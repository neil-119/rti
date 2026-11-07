export function safeTarget(value: unknown): string {
  if (typeof value !== 'string') return '/';
  const raw = value.trim();
  if (raw.length === 0) return '/';
  if (!raw.startsWith('/')) return '/';
  if (raw.startsWith('//')) return '/';
  if (raw.includes('\\')) return '/';
  try {
    const url = new URL(raw, 'https://rti.invalid');
    if (url.origin !== 'https://rti.invalid') return '/';
    const path = url.pathname + url.search;
    if (!path.startsWith('/') || path.startsWith('//') || path.includes('\\')) return '/';
    return path;
  } catch {
    return '/';
  }
}
