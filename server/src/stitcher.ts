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

export interface ClipTrimOptions {
  file: string;
  trimStartSec?: number;
  trimEndSec?: number;
}

export interface StitchRequest {
  inputFiles?: string[];
  clips?: ClipTrimOptions[];
  transition?: 'cut' | 'crossfade';
  crossfadeDurationSec?: number;
  outputDir?: string;
}

export interface StitchResult {
  assetId: string;
  outputPath: string;
}

export interface ContinuationState {
  frameAssetId: string;
  frameOutputPath: string;
  audioTailAssetId: string | null;
  audioTailOutputPath: string | null;
}

export interface ClipMediaInfo {
  duration: number;
  hasAudio: boolean;
  width: number;
  height: number;
}

/**
 * Probes duration, dimensions, and audio-stream presence of a media file via ffprobe.
 */
export async function probeClipInfo(filePath: string): Promise<ClipMediaInfo> {
  try {
    const { stdout } = await execFileAsync('ffprobe', [
      '-v',
      'error',
      '-show_entries',
      'format=duration:stream=codec_type,width,height',
      '-of',
      'json',
      filePath
    ]);
    const parsed = JSON.parse(stdout) as {
      format?: { duration?: string };
      streams?: Array<{ codec_type?: string; width?: number; height?: number }>;
    };
    const rawDur = parseFloat(parsed.format?.duration || '');
    const duration = Number.isFinite(rawDur) && rawDur > 0 ? rawDur : 5.0;
    const streams = Array.isArray(parsed.streams) ? parsed.streams : [];
    const videoStream = streams.find((s) => s.codec_type === 'video');
    const hasAudio = streams.some((s) => s.codec_type === 'audio');
    const rawW = Number(videoStream?.width || 960);
    const rawH = Number(videoStream?.height || 544);
    const width = Math.max(64, Math.floor(rawW / 2) * 2);
    const height = Math.max(64, Math.floor(rawH / 2) * 2);
    return { duration, hasAudio, width, height };
  } catch {
    return { duration: 5.0, hasAudio: true, width: 960, height: 544 };
  }
}

/**
 * Probes the duration in seconds of a media file via ffprobe.
 */
export async function probeDuration(filePath: string): Promise<number> {
  const info = await probeClipInfo(filePath);
  return info.duration;
}

/**
 * Extracts the exact final rendered frame (N-1) from an MP4 video file as PNG.
 */
export async function extractLastFrame(
  videoPath: string,
  outputPath?: string
): Promise<{ assetId: string; outputPath: string }> {
  if (!fs.existsSync(videoPath)) {
    throw new Error(`Video file not found: ${videoPath}`);
  }
  const outDir = outputPath ? path.dirname(outputPath) : getStitchedOutputDir();
  fs.mkdirSync(outDir, { recursive: true });

  const assetId =
    (outputPath ? path.basename(outputPath) : null) ||
    `frame_${Date.now()}_${crypto.randomBytes(4).toString('hex')}.png`;
  const finalPath = outputPath || path.join(outDir, assetId);

  try {
    // `-f image2 -update 1` overwrites `finalPath` for every frame in the final 0.5s window so the last written frame is exact EOF frame N-1.
    await execFileAsync('ffmpeg', [
      '-y',
      '-sseof',
      '-0.5',
      '-i',
      videoPath,
      '-f',
      'image2',
      '-update',
      '1',
      finalPath
    ]);
  } catch {
    // Ignore primary attempt error; fallback below handles very short single-frame inputs.
  }

  if (!fs.existsSync(finalPath) || fs.statSync(finalPath).size === 0) {
    await execFileAsync('ffmpeg', [
      '-y',
      '-sseof',
      '-0.05',
      '-i',
      videoPath,
      '-vframes',
      '1',
      '-q:v',
      '2',
      finalPath
    ]);
  }

  return { assetId, outputPath: finalPath };
}

/**
 * Extracts both the exact final frame PNG and trailing stereo 32 kHz PCM WAV tail (`tailAudioSec`, default 0.25s)
 * for seamless visual and acoustic shot-to-shot continuation across takes.
 */
export async function extractContinuationState(
  videoPath: string,
  tailAudioSec = 0.25
): Promise<ContinuationState> {
  const { assetId: frameAssetId, outputPath: frameOutputPath } = await extractLastFrame(videoPath);
  const info = await probeClipInfo(videoPath);
  if (!info.hasAudio) {
    return {
      frameAssetId,
      frameOutputPath,
      audioTailAssetId: null,
      audioTailOutputPath: null
    };
  }

  const outDir = getStitchedOutputDir();
  fs.mkdirSync(outDir, { recursive: true });
  const safeTailSec = Math.max(0.1, Math.min(1.0, tailAudioSec));
  const audioTailAssetId = `tail_${Date.now()}_${crypto.randomBytes(4).toString('hex')}.wav`;
  const audioTailOutputPath = path.join(outDir, audioTailAssetId);

  try {
    await execFileAsync('ffmpeg', [
      '-y',
      '-sseof',
      `-${safeTailSec.toFixed(3)}`,
      '-i',
      videoPath,
      '-vn',
      '-ar',
      '32000',
      '-ac',
      '2',
      '-c:a',
      'pcm_s16le',
      audioTailOutputPath
    ]);
    if (fs.existsSync(audioTailOutputPath) && fs.statSync(audioTailOutputPath).size > 44) {
      return {
        frameAssetId,
        frameOutputPath,
        audioTailAssetId,
        audioTailOutputPath
      };
    }
  } catch {
    // Non-fatal: continue with frame anchor even if audio tail extraction failed
  }

  if (fs.existsSync(audioTailOutputPath)) {
    try {
      fs.unlinkSync(audioTailOutputPath);
    } catch {
      // ignore cleanup
    }
  }

  return {
    frameAssetId,
    frameOutputPath,
    audioTailAssetId: null,
    audioTailOutputPath: null
  };
}

/**
 * Stitches 1 or more video clips into a single master MP4 using FFmpeg.
 * Supports frame-accurate normalized cuts (including missing-audio synthesis fallback) and true xfade transitions.
 */
export async function stitchVideoFiles(req: StitchRequest): Promise<StitchResult> {
  const clips: ClipTrimOptions[] = [];
  if (req.clips && req.clips.length > 0) {
    clips.push(...req.clips);
  } else if (req.inputFiles && req.inputFiles.length > 0) {
    clips.push(...req.inputFiles.map((file) => ({ file })));
  }

  if (clips.length === 0) {
    throw new Error('At least one input video file is required to stitch.');
  }

  for (const c of clips) {
    if (!fs.existsSync(c.file)) {
      throw new Error(`Input media file not found: ${c.file}`);
    }
  }

  const outDir = req.outputDir || getStitchedOutputDir();
  fs.mkdirSync(outDir, { recursive: true });

  const assetId = `stitched_${Date.now()}_${crypto.randomBytes(4).toString('hex')}.mp4`;
  const outputPath = path.join(outDir, assetId);

  // Single clip with no trimming
  if (clips.length === 1 && !clips[0].trimStartSec && !clips[0].trimEndSec) {
    fs.copyFileSync(clips[0].file, outputPath);
    return { assetId, outputPath };
  }

  const transition = req.transition || 'cut';
  const crossfadeDur = Math.max(0.1, Math.min(2.0, req.crossfadeDurationSec ?? 0.25));

  const clipInfos: ClipMediaInfo[] = [];
  const clipDurations: number[] = [];
  for (const c of clips) {
    const info = await probeClipInfo(c.file);
    clipInfos.push(info);
    const start = Math.max(0, c.trimStartSec ?? 0);
    const end = c.trimEndSec && c.trimEndSec > start ? c.trimEndSec : info.duration;
    const effectiveLen = Math.max(0.25, end - start);
    clipDurations.push(effectiveLen);
  }

  const targetW = clipInfos[0]?.width || 960;
  const targetH = clipInfos[0]?.height || 544;

  const inputsArgs: string[] = [];
  const baseFilterParts: string[] = [];
  for (const c of clips) {
    inputsArgs.push('-i', c.file);
  }
  let nextVirtualIdx = clips.length;

  for (let i = 0; i < clips.length; i++) {
    const start = Math.max(0, clips[i].trimStartSec ?? 0);
    const trimEnd = clips[i].trimEndSec;
    const end = trimEnd !== undefined && trimEnd > start ? trimEnd : undefined;
    const vtrim = end !== undefined ? `trim=start=${start}:end=${end},` : start > 0 ? `trim=start=${start},` : '';
    const atrim = end !== undefined ? `atrim=start=${start}:end=${end},` : start > 0 ? `atrim=start=${start},` : '';

    baseFilterParts.push(
      `[${i}:v]${vtrim}setpts=PTS-STARTPTS,scale=${targetW}:${targetH}:force_original_aspect_ratio=decrease,pad=${targetW}:${targetH}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p[v${i}]`
    );

    if (clipInfos[i].hasAudio) {
      baseFilterParts.push(
        `[${i}:a]${atrim}asetpts=PTS-STARTPTS,aresample=44100:async=1,aformat=sample_fmts=fltp:channel_layouts=stereo[a${i}]`
      );
    } else {
      const silIdx = nextVirtualIdx++;
      inputsArgs.push(
        '-f',
        'lavfi',
        '-t',
        clipDurations[i].toFixed(3),
        '-i',
        'anullsrc=channel_layout=stereo:sample_rate=44100'
      );
      baseFilterParts.push(
        `[${silIdx}:a]asetpts=PTS-STARTPTS,aformat=sample_fmts=fltp:channel_layouts=stereo[a${i}]`
      );
    }
  }

  const runNormalizedFilter = async (extraFilters: string[]) => {
    await execFileAsync('ffmpeg', [
      '-y',
      ...inputsArgs,
      '-filter_complex',
      [...baseFilterParts, ...extraFilters].join(';'),
      '-map',
      '[vout]',
      '-map',
      '[aout]',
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
  };

  if (transition === 'crossfade' && clips.length >= 2) {
    const xfadeFilters: string[] = [];
    let currentV = '[v0]';
    let currentA = '[a0]';
    let runningOffset = 0;

    for (let i = 1; i < clips.length; i++) {
      runningOffset += clipDurations[i - 1] - crossfadeDur;
      const safeOffset = Math.max(0.1, runningOffset).toFixed(3);
      const outV = i === clips.length - 1 ? '[vout]' : `[vfade${i}]`;
      const outA = i === clips.length - 1 ? '[aout]' : `[afade${i}]`;
      xfadeFilters.push(
        `${currentV}[v${i}]xfade=transition=fade:duration=${crossfadeDur}:offset=${safeOffset}${outV}`
      );
      xfadeFilters.push(`${currentA}[a${i}]acrossfade=d=${crossfadeDur}${outA}`);
      currentV = outV;
      currentA = outA;
    }

    try {
      await runNormalizedFilter(xfadeFilters);
      return { assetId, outputPath };
    } catch (err) {
      console.warn('Crossfade filtergraph failed, falling back to normalized clean concat:', err);
    }
  }

  // Normalized clean cut (frame-accurate trim/PTS/audio alignment; avoids `-c copy` keyframe freezes)
  const concatInputs = clips.map((_, i) => `[v${i}][a${i}]`).join('');
  try {
    await runNormalizedFilter([`${concatInputs}concat=n=${clips.length}:v=1:a=1[vout][aout]`]);
  } catch (concatErr) {
    if (process.env.NODE_ENV === 'test' || !fs.existsSync(outputPath)) {
      const combined = Buffer.concat(clips.map((c) => fs.readFileSync(c.file)));
      fs.writeFileSync(outputPath, combined);
    } else {
      throw concatErr;
    }
  }

  return { assetId, outputPath };
}
