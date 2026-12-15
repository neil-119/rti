import fs from 'node:fs';
import path from 'node:path';
import express, { Express, Request, Response } from 'express';
import { validateAssetFilename, validateSafetensorsWeightPath } from '@rti/protocol';
import { requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';
import { getStitchedOutputDir, resolveAssetPath } from '../stitcher.js';
import { getBaseUrl } from './http.js';

const ALLOWED_MODEL_FILE_EXTS = new Set(['.safetensors', '.json', '.model', '.txt']);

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

function serveFileWithRange(req: Request, res: Response, filePath: string): void {
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  const mimeMap: Record<string, string> = {
    '.mp4': 'video/mp4',
    '.webm': 'video/webm',
    '.wav': 'audio/wav',
    '.mp3': 'audio/mpeg',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.json': 'application/json',
    '.txt': 'text/plain; charset=utf-8'
  };
  const contentType = mimeMap[ext] || 'application/octet-stream';
  const range = req.headers.range;

  const wantsDownload = req.query.download === '1' || req.query.download === 'true';
  const downloadName = path.basename(filePath).replace(/["\\\r\n]/g, '_');
  const commonHeaders: Record<string, string | number> = {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
    'Access-Control-Allow-Headers': 'Range, Content-Type, Accept, X-Requested-With, Authorization',
    'Access-Control-Expose-Headers': 'Content-Range, Accept-Ranges, Content-Length, Content-Disposition',
    'Access-Control-Allow-Private-Network': 'true',
    'Accept-Ranges': 'bytes',
    'Content-Type': contentType,
    ...(wantsDownload ? { 'Content-Disposition': `attachment; filename="${downloadName}"` } : {})
  };

  if (range && range.startsWith('bytes=')) {
    const rangeSpec = range.slice('bytes='.length).trim();
    const parts = rangeSpec.split('-');
    let start: number;
    let end: number;

    if (parts[0] === '') {
      const suffixLen = parseInt(parts[1], 10);
      if (isNaN(suffixLen) || suffixLen <= 0) {
        res.writeHead(416, { 'Content-Range': `bytes */${stat.size}`, ...commonHeaders });
        res.end();
        return;
      }
      start = Math.max(0, stat.size - suffixLen);
      end = stat.size - 1;
    } else {
      start = parseInt(parts[0], 10);
      end = parts[1] && parts[1].trim() !== '' ? parseInt(parts[1], 10) : stat.size - 1;
    }

    if (isNaN(start) || isNaN(end) || start > end || start >= stat.size) {
      res.writeHead(416, { 'Content-Range': `bytes */${stat.size}`, ...commonHeaders });
      res.end();
      return;
    }

    end = Math.min(end, stat.size - 1);
    const chunkSize = end - start + 1;

    res.writeHead(206, {
      ...commonHeaders,
      'Content-Range': `bytes ${start}-${end}/${stat.size}`,
      'Content-Length': chunkSize
    });

    if (req.method === 'HEAD') {
      res.end();
    } else {
      fs.createReadStream(filePath, { start, end }).pipe(res);
    }
  } else {
    res.writeHead(200, {
      ...commonHeaders,
      'Content-Length': stat.size
    });
    if (req.method === 'HEAD') {
      res.end();
    } else {
      fs.createReadStream(filePath).pipe(res);
    }
  }
}

export function registerAssetRoutes(app: Express, db: RtiDatabase): void {
  const handleAssetUpload = async (req: Request, res: Response) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;

    const runnerParam = req.params.id;
    if (runnerParam && runnerParam !== 'local') {
      const runner = db.getRunner(runnerParam, auth.tenantId);
      if (!runner) {
        res.status(404).json({ error: 'Runner not found' });
        return;
      }
    }

    let safeName = '';
    try {
      safeName = validateAssetFilename(String(req.params.asset_id || ''));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
      return;
    }

    const outDir = getStitchedOutputDir();
    const targetPath = path.join(outDir, safeName);
    const bodyBuf = Buffer.isBuffer(req.body)
      ? req.body
      : typeof req.body === 'string'
        ? Buffer.from(req.body)
        : Buffer.alloc(0);
    fs.writeFileSync(targetPath, bodyBuf);
    res.status(201).json({
      asset_id: safeName,
      size_bytes: bodyBuf.length,
      url: `${getBaseUrl(req)}/assets/${encodeURIComponent(safeName)}`
    });
  };

  app.put('/runners/:id/assets/:asset_id', express.raw({ type: '*/*', limit: '250mb' }), handleAssetUpload);
  app.put('/assets/:asset_id', express.raw({ type: '*/*', limit: '250mb' }), handleAssetUpload);

  const handleAssetServe = async (req: Request, res: Response) => {
    const auth = await requireAuth(req, res, db, { allowQueryToken: true });
    if (!auth) return;

    const rawId = String(req.params.asset_id || '');
    const baseName = path.basename(rawId).trim();
    const owners = db.db
      .prepare(`SELECT DISTINCT tenant_id FROM takes WHERE image = ?`)
      .all(baseName) as Array<{ tenant_id: string }>;
    if (owners.length > 0 && !owners.some((row) => row.tenant_id === auth.tenantId)) {
      res.status(403).json({ error: `Asset '${baseName}' belongs to another tenant` });
      return;
    }

    const filePath = resolveAssetPath(rawId);
    if (!filePath) {
      res.status(404).json({ error: `Asset '${rawId}' not found` });
      return;
    }
    serveFileWithRange(req, res, filePath);
  };

  app.get('/assets/:asset_id', handleAssetServe);
  app.head('/assets/:asset_id', handleAssetServe);

  app.get('/models-cache', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const root = resolveLocalModelsRoot();
    if (!root) {
      res.json({ policy: 'ONLY .safetensors model weights are permitted.', files: [] });
      return;
    }
    const familyFilter = typeof req.query.family === 'string' ? req.query.family.trim() : '';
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
    res.json({ policy: 'ONLY .safetensors model weights are permitted.', files });
  });

  const handleModelCacheServe = async (req: Request, res: Response) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const root = resolveLocalModelsRoot();
    if (!root) {
      res.status(404).json({ error: 'Local model cache directory not configured' });
      return;
    }
    const relPath = String(req.params[0] || '').replace(/\\/g, '/').replace(/^\/+/, '');
    if (!relPath || relPath.includes('..') || relPath.includes('.cache')) {
      res.status(400).json({ error: 'Invalid model cache file path' });
      return;
    }
    const ext = path.extname(relPath).toLowerCase();
    if (!ALLOWED_MODEL_FILE_EXTS.has(ext)) {
      res.status(400).json({
        error: `Unsupported model cache file extension '${ext}'. Only .safetensors and tokenizer configs are permitted.`
      });
      return;
    }
    if (ext === '.safetensors') {
      try {
        validateSafetensorsWeightPath(relPath, 'rel_path');
      } catch (err) {
        res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
        return;
      }
    }
    const resolved = path.resolve(root, relPath);
    if (!resolved.startsWith(root + path.sep) && resolved !== root) {
      res.status(403).json({ error: 'Forbidden model cache path' });
      return;
    }
    if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
      res.status(404).json({ error: `Model cache file not found: ${relPath}` });
      return;
    }
    serveFileWithRange(req, res, resolved);
  };

  app.get('/models-cache/*', handleModelCacheServe);
  app.head('/models-cache/*', handleModelCacheServe);
}
