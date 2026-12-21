import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { contentTypeForAsset, parseByteRange, safeDecodeSegment } from '@rti/core';
import { validateAssetFilename, validateSafetensorsWeightPath } from '@rti/protocol';
import type { Context, Hono } from 'hono';
import { requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';
import { getStitchedOutputDir, resolveAssetPath } from '../stitcher.js';
import { getBaseUrl } from './http.js';

const ALLOWED_MODEL_FILE_EXTS = new Set(['.safetensors', '.json', '.model', '.txt']);
const MAX_UPLOAD_BYTES = 250 * 1024 * 1024;

function resolveLocalModelsRoot(): string | null {
  const candidates = [
    process.env.RTI_LOCAL_MODELS_DIR,
    '/app/models',
    path.resolve(process.cwd(), 'models'),
    path.resolve(process.cwd(), '..', 'models')
  ].filter((v): v is string => typeof v === 'string' && v.trim().length > 0);
  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isDirectory()) {
      return path.resolve(candidate);
    }
  }
  return null;
}

function serveFileWithRange(c: Context, filePath: string): Response {
  const stat = fs.statSync(filePath);
  const contentType = contentTypeForAsset(filePath);
  const range = c.req.header('range');
  const wantsDownload = c.req.query('download') === '1' || c.req.query('download') === 'true';
  const downloadName = path.basename(filePath).replace(/["\\\r\n]/g, '_');

  const headers = new Headers({
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
    'Access-Control-Allow-Headers': 'Range, Content-Type, Accept, X-Requested-With, Authorization',
    'Access-Control-Expose-Headers': 'Content-Range, Accept-Ranges, Content-Length, Content-Disposition',
    'Access-Control-Allow-Private-Network': 'true',
    'Accept-Ranges': 'bytes',
    'Content-Type': contentType
  });
  if (wantsDownload) {
    headers.set('Content-Disposition', `attachment; filename="${downloadName}"`);
  }

  const parsedRange = parseByteRange(range, stat.size);
  if (parsedRange === 'unsatisfiable') {
    headers.set('Content-Range', `bytes */${stat.size}`);
    return new Response(null, { status: 416, headers });
  }

  if (parsedRange) {
    headers.set('Content-Range', `bytes ${parsedRange.start}-${parsedRange.end}/${stat.size}`);
    headers.set('Content-Length', String(parsedRange.length));
    if (c.req.method === 'HEAD') {
      return new Response(null, { status: 206, headers });
    }
    const nodeStream = fs.createReadStream(filePath, { start: parsedRange.start, end: parsedRange.end });
    return new Response(Readable.toWeb(nodeStream) as ReadableStream<Uint8Array>, {
      status: 206,
      headers
    });
  }

  headers.set('Content-Length', String(stat.size));
  if (c.req.method === 'HEAD') {
    return new Response(null, { status: 200, headers });
  }
  const nodeStream = fs.createReadStream(filePath);
  return new Response(Readable.toWeb(nodeStream) as ReadableStream<Uint8Array>, {
    status: 200,
    headers
  });
}

export function registerAssetRoutes(app: Hono, db: RtiDatabase): void {
  const handleAssetUpload = async (c: Context) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;

    const runnerParam = c.req.param('id');
    if (runnerParam && runnerParam !== 'local') {
      const runner = db.getRunner(runnerParam, auth.tenantId);
      if (!runner) {
        return c.json({ error: 'Runner not found' }, 404);
      }
    }

    let safeName = '';
    try {
      safeName = validateAssetFilename(String(c.req.param('asset_id') || ''));
    } catch (err) {
      return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
    }

    const contentLength = Number(c.req.header('content-length') || 0);
    if (Number.isFinite(contentLength) && contentLength > MAX_UPLOAD_BYTES) {
      return c.json({ error: `Asset exceeds max size (${MAX_UPLOAD_BYTES} bytes)` }, 413);
    }

    let bodyBuf: Buffer;
    if (c.req.raw.body) {
      const reader = c.req.raw.body.getReader();
      const chunks: Uint8Array[] = [];
      let totalBytes = 0;
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!value) continue;
          totalBytes += value.byteLength;
          if (totalBytes > MAX_UPLOAD_BYTES) {
            await reader.cancel().catch(() => {});
            return c.json({ error: `Asset exceeds max size (${MAX_UPLOAD_BYTES} bytes)` }, 413);
          }
          chunks.push(value);
        }
      } finally {
        reader.releaseLock();
      }
      bodyBuf = Buffer.concat(chunks, totalBytes);
    } else {
      const arrayBuf = await c.req.raw.arrayBuffer();
      if (arrayBuf.byteLength > MAX_UPLOAD_BYTES) {
        return c.json({ error: `Asset exceeds max size (${MAX_UPLOAD_BYTES} bytes)` }, 413);
      }
      bodyBuf = Buffer.from(arrayBuf);
    }
    const targetPath = path.join(getStitchedOutputDir(), safeName);
    fs.writeFileSync(targetPath, bodyBuf);
    return c.json(
      {
        asset_id: safeName,
        size_bytes: bodyBuf.length,
        url: `${getBaseUrl(c.req.raw)}/assets/${encodeURIComponent(safeName)}`
      },
      201
    );
  };

  app.put('/runners/:id/assets/:asset_id', handleAssetUpload);
  app.put('/assets/:asset_id', handleAssetUpload);

  const handleAssetServe = async (c: Context) => {
    const auth = await requireAuth(c, db, { allowQueryToken: true });
    if (auth instanceof Response) return auth;

    const rawId = String(c.req.param('asset_id') || '');
    const baseName = path.basename(rawId).trim();
    const owners = db.db
      .prepare(`SELECT DISTINCT tenant_id FROM takes WHERE image = ?`)
      .all(baseName) as Array<{ tenant_id: string }>;
    if (owners.length > 0 && !owners.some((row) => row.tenant_id === auth.tenantId)) {
      return c.json({ error: `Asset '${baseName}' belongs to another tenant` }, 403);
    }

    const filePath = resolveAssetPath(rawId);
    if (!filePath) {
      return c.json({ error: `Asset '${rawId}' not found` }, 404);
    }
    return serveFileWithRange(c, filePath);
  };

  app.get('/assets/:asset_id', handleAssetServe);
  app.on('HEAD', '/assets/:asset_id', handleAssetServe);

  app.get('/models-cache', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const root = resolveLocalModelsRoot();
    if (!root) {
      return c.json({ policy: 'ONLY .safetensors model weights are permitted.', files: [] });
    }
    const familyFilter = (c.req.query('family') || '').trim();
    const files: Array<{ rel_path: string; size_bytes: number }> = [];
    const walk = (dir: string, relBase: string) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (entry.name === '.cache' || entry.name.startsWith('.')) continue;
        const full = path.join(dir, entry.name);
        const rel = relBase ? `${relBase}/${entry.name}` : entry.name;
        if (entry.isDirectory()) {
          if (familyFilter && !relBase && entry.name !== familyFilter) continue;
          walk(full, rel);
        } else if (entry.isFile()) {
          const ext = path.extname(entry.name).toLowerCase();
          if (!ALLOWED_MODEL_FILE_EXTS.has(ext)) continue;
          if (ext === '.safetensors') {
            try {
              validateSafetensorsWeightPath(rel, 'rel_path');
            } catch {
              continue;
            }
          }
          files.push({ rel_path: rel, size_bytes: fs.statSync(full).size });
        }
      }
    };
    walk(root, '');
    return c.json({ policy: 'ONLY .safetensors model weights are permitted.', files });
  });

  const handleModelCacheServe = async (c: Context) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const root = resolveLocalModelsRoot();
    if (!root) {
      return c.json({ error: 'Local model cache directory not configured' }, 404);
    }
    const url = new URL(c.req.raw.url);
    const decodedPath = safeDecodeSegment(url.pathname.replace(/^\/models-cache\/?/, ''));
    if (decodedPath === null) {
      return c.json({ error: 'Invalid model cache file path encoding' }, 400);
    }
    const relPath = decodedPath.replace(/\\/g, '/').replace(/^\/+/, '');
    if (!relPath || relPath.includes('..') || relPath.includes('.cache')) {
      return c.json({ error: 'Invalid model cache file path' }, 400);
    }
    const ext = path.extname(relPath).toLowerCase();
    if (!ALLOWED_MODEL_FILE_EXTS.has(ext)) {
      return c.json(
        {
          error: `Unsupported model cache file extension '${ext}'. Only .safetensors and tokenizer configs are permitted.`
        },
        400
      );
    }
    if (ext === '.safetensors') {
      try {
        validateSafetensorsWeightPath(relPath, 'rel_path');
      } catch (err) {
        return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
      }
    }
    const resolved = path.resolve(root, relPath);
    if (!resolved.startsWith(root + path.sep) && resolved !== root) {
      return c.json({ error: 'Forbidden model cache path' }, 403);
    }
    if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
      return c.json({ error: `Model cache file not found: ${relPath}` }, 404);
    }
    return serveFileWithRange(c, resolved);
  };

  app.get('/models-cache/*', handleModelCacheServe);
  app.on('HEAD', '/models-cache/*', handleModelCacheServe);
}
