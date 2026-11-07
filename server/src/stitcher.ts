import { execFile } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

export function getAssetSearchDirs(): string[] {
  const dirs: string[] = [];
  if (process.env.RTI_STITCHED_DIR) dirs.push(process.env.RTI_STITCHED_DIR);
  if (process.env.RTI_ENCLAVE_DIR) dirs.push(process.env.RTI_ENCLAVE_DIR);
  if (process.env.RTI_STATIC_ASSETS_DIR) dirs.push(process.env.RTI_STATIC_ASSETS_DIR);
  if (process.env.RTI_SAMPLE_OUTPUT_DIR) dirs.push(process.env.RTI_SAMPLE_OUTPUT_DIR);

  const cwd = process.cwd();
  dirs.push(
    path.resolve(cwd, 'static/assets'),
    path.resolve(cwd, 'server/static/assets'),
    path.resolve(cwd, '../sample_output'),
    path.resolve(cwd, 'sample_output'),
    path.resolve(cwd, '../archive/backend/static/assets'),
    path.join(os.homedir(), '.rti', 'enclave')
  );

  return Array.from(new Set(dirs));
}

export function resolveAssetPath(assetId: string): string | null {
  const safeName = path.basename(assetId);
  if (!safeName || safeName !== assetId) {
    return null;
  }
  for (const dir of getAssetSearchDirs()) {
    const candidate = path.join(dir, safeName);
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      return candidate;
    }
  }
  return null;
}

export function getStitchedOutputDir(): string {
  const dir =
    process.env.RTI_STITCHED_DIR ||
    process.env.RTI_ENCLAVE_DIR ||
    path.resolve(process.cwd(), 'static/assets');
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export interface StitchRequest {
  inputFiles: string[];
  transition?: 'cut' | 'crossfade';
  crossfadeDurationSec?: number;
  outputDir?: string;
}

export interface StitchResult {
  assetId: string;
  outputPath: string;
}

/**
 * Stitches 1 or more video clips into a single master MP4 using FFmpeg.
 * If only 1 file is provided or FFmpeg is unavailable in a unit test environment,
 * falls back gracefully where appropriate.
 */
export async function stitchVideoFiles(req: StitchRequest): Promise<StitchResult> {
  if (!req.inputFiles || req.inputFiles.length === 0) {
    throw new Error('At least one input video file is required to stitch.');
  }

  for (const file of req.inputFiles) {
    if (!fs.existsSync(file)) {
      throw new Error(`Input media file not found: ${file}`);
    }
  }

  const outDir = req.outputDir || getStitchedOutputDir();
  fs.mkdirSync(outDir, { recursive: true });

  const assetId = `stitched_${Date.now()}_${crypto.randomBytes(4).toString('hex')}.mp4`;
  const outputPath = path.join(outDir, assetId);

  if (req.inputFiles.length === 1) {
    fs.copyFileSync(req.inputFiles[0], outputPath);
    return { assetId, outputPath };
  }

  const listFile = path.join(os.tmpdir(), `rti_concat_${crypto.randomUUID()}.txt`);
  const listContent = req.inputFiles
    .map((f) => `file '${f.replace(/\\/g, '/').replace(/'/g, "'\\''")}'`)
    .join('\n');
  fs.writeFileSync(listFile, listContent, 'utf8');

  try {
    // Normalize all inputs to a consistent H.264 + AAC stream so clips with/without audio or
    // differing timebases concatenate cleanly without glitches.
    await execFileAsync('ffmpeg', [
      '-y',
      '-f',
      'concat',
      '-safe',
      '0',
      '-i',
      listFile,
      '-c:v',
      'libx264',
      '-pix_fmt',
      'yuv420p',
      '-preset',
      'fast',
      '-crf',
      '18',
      '-c:a',
      'aac',
      '-b:a',
      '192k',
      '-movflags',
      '+faststart',
      outputPath
    ]);
  } finally {
    try {
      fs.unlinkSync(listFile);
    } catch {
      // ignore cleanup error
    }
  }

  return { assetId, outputPath };
}
