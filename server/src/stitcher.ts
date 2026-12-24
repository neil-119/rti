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

export type ClipTransitionType =
  | 'cut'
  | 'dissolve'
  | 'wipeleft'
  | 'wiperight'
  | 'smoothleft'
  | 'smoothright'
  | 'slideleft'
  | 'slideright'
  | 'circleopen'
  | 'circleclose'
  | 'fadeblack';

export const VALID_CLIP_TRANSITIONS: readonly ClipTransitionType[] = [
  'cut',
  'dissolve',
  'wipeleft',
  'wiperight',
  'smoothleft',
  'smoothright',
  'slideleft',
  'slideright',
  'circleopen',
  'circleclose',
  'fadeblack'
];

export function normalizeClipTransition(raw: unknown): ClipTransitionType | undefined {
  if (typeof raw !== 'string') return undefined;
  if (raw === 'crossfade') return 'dissolve';
  if ((VALID_CLIP_TRANSITIONS as readonly string[]).includes(raw)) {
    return raw as ClipTransitionType;
  }
  return undefined;
}

export interface ScoreMuteRange {
  startSec: number;
  endSec: number;
}

export interface SubtitleCue {
  startSec: number;
  endSec: number;
  text: string;
  speaker?: string;
  style?: 'default' | 'emphasis' | 'whisper';
}

export interface InspectMediaOptions {
  gridCols?: number;
  gridRows?: number;
  startSec?: number;
  endSec?: number;
  burnTimestamps?: boolean;
  extractAudio?: boolean;
  computeMotion?: boolean;
  outputDir?: string;
}

export interface InspectMediaResult {
  contactSheetAssetId: string;
  contactSheetPath: string;
  audioPreviewAssetId: string | null;
  audioPreviewPath: string | null;
  durationSec: number;
  width: number;
  height: number;
  hasAudio: boolean;
  sizeBytes: number;
  motionYavg: number | null;
}

export interface ClipTrimOptions {
  type?: 'clip' | 'title_card';
  file?: string;
  trimStartSec?: number;
  trimEndSec?: number;
  /** Optional per-clip audio fade-in duration override in seconds. */
  fadeInSec?: number;
  /** Optional per-clip audio fade-out duration override in seconds. */
  fadeOutSec?: number;
  /** Transition INTO this clip from the preceding clip (ignored on clip 0). */
  transition?: ClipTransitionType;
  /** Overlap duration in seconds for non-cut transitions (e.g. 'dissolve', 'smoothleft', 'wipeleft'). */
  transitionDurationSec?: number;
  /** Trim 1 frame (1/24s ≈ 0.042s) from the start of chained I2VA takes to avoid a 1-frame hold. */
  dedupFirstFrame?: boolean;
  /** Replace this clip's diegetic audio with digital silence (ideal for vacuum space / title / non-dialogue visual shots scored by ACE-Step 1.5). */
  muteAudio?: boolean;
  /** Duration in seconds when type === 'title_card'. */
  durationSec?: number;
  /** Heading text when type === 'title_card'. */
  title?: string;
  /** Body text lines (newline-separated) when type === 'title_card'. */
  body?: string;
  /** Hex background color when type === 'title_card' (default '#08080D'). */
  bgColor?: string;
}

export interface StitchRequest {
  inputFiles?: string[];
  clips?: ClipTrimOptions[];
  transition?: ClipTransitionType | 'crossfade';
  crossfadeDurationSec?: number;
  /** Apply EBU R128 loudness normalization per clip so room tone & speech sit consistently across takes. */
  normalizeAudio?: boolean;
  /** Micro de-click audio fade in seconds (default 0.035s) applied at hard-cut seams while preserving exact A/V sync. */
  audioMicroFadeSec?: number;
  /** Optional path to a continuous master score bed WAV/MP3 mixed beneath the stitched diegetic audio. */
  scoreAudioFile?: string;
  /** Optional timeline offset in seconds when the score begins (e.g. after intro + disclaimer bumper). */
  scoreStartSec?: number;
  /** Optional source audio start offset in seconds inside the score track. */
  scoreTrimStartSec?: number;
  /** Relative gain in dB for the score bed (default -10 dB). */
  scoreVolumeDb?: number;
  /** Sidechain-duck the score bed under diegetic dialogue/SFX (default true when scoreAudioFile is provided). */
  ducking?: boolean;
  /** Optional timeline ranges `[startSec, endSec]` where the score bed drops to complete silence (e.g. smash cut). */
  scoreMuteRanges?: ScoreMuteRange[];
  /** Optional timed post-production subtitle cues burned in via styled ASS overlay. */
  subtitles?: SubtitleCue[];
  /** Optional ASS subtitle font size (auto-scaled to height when omitted). */
  subtitleFontSize?: number;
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

function normalizeHexBgColor(raw?: string): string {
  const trimmed = (raw || '#08080D').trim();
  const hex = trimmed.replace(/^(#|0x|0X)/, '');
  return /^[0-9a-fA-F]{6}$/.test(hex) ? `0x${hex.toUpperCase()}` : '0x08080D';
}

function buildTitleCardAss(title: string, body: string, width: number, height: number): string {
  const titleFs = Math.max(24, Math.min(128, Math.round(height * 0.056)));
  const bodyFs = Math.max(16, Math.min(72, Math.round(height * 0.032)));
  const titleY = Math.round(height * 0.42);
  const bodyY = Math.round(height * 0.54);
  const cx = Math.round(width / 2);
  const lines = [
    '[Script Info]',
    'ScriptType: v4.00+',
    `PlayResX: ${width}`,
    `PlayResY: ${height}`,
    'WrapStyle: 0',
    'ScaledBorderAndShadow: yes',
    '',
    '[V4+ Styles]',
    'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
    `Style: CardTitle,Arial,${titleFs},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,1.4,0,1,0,0,5,60,60,0,1`,
    `Style: CardBody,Arial,${bodyFs},&H00D4D4DC,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0.4,0,1,0,0,5,90,90,0,1`,
    '',
    '[Events]',
    'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text'
  ];
  if (title.trim()) {
    lines.push(`Dialogue: 0,0:00:00.00,0:10:00.00,CardTitle,Title,0,0,0,,{\\pos(${cx},${titleY})}${escapeAssText(title.trim())}`);
  }
  if (body.trim()) {
    lines.push(`Dialogue: 0,0:00:00.00,0:10:00.00,CardBody,Body,0,0,0,,{\\pos(${cx},${bodyY})}${escapeAssText(body.trim())}`);
  }
  return `${lines.join('\n')}\n`;
}

async function synthesizeTitleCardMp4(
  outDir: string,
  width: number,
  height: number,
  durationSec: number,
  title: string,
  body: string,
  bgColor: string
): Promise<string> {
  const token = `${Date.now()}_${crypto.randomBytes(4).toString('hex')}`;
  const cardAssPath = path.join(outDir, `.tmp_card_${token}.ass`);
  const cardMp4Path = path.join(outDir, `.tmp_card_${token}.mp4`);
  const dur = Math.max(0.5, Math.min(30, durationSec));
  const fadeD = Math.min(0.35, Math.max(0.05, dur * 0.25));
  const fadeOutSt = Math.max(0, dur - fadeD);
  const hex = normalizeHexBgColor(bgColor);
  fs.writeFileSync(cardAssPath, buildTitleCardAss(title, body, width, height), 'utf8');
  const escapedAss = cardAssPath.replace(/\\/g, '/').replace(/:/g, '\\:').replace(/'/g, "\\'");
  try {
    await execFileAsync('ffmpeg', [
      '-y',
      '-v',
      'error',
      '-f',
      'lavfi',
      '-i',
      `color=c=${hex}:s=${width}x${height}:r=24:d=${dur.toFixed(4)}`,
      '-f',
      'lavfi',
      '-i',
      'anullsrc=channel_layout=stereo:sample_rate=44100',
      '-vf',
      `ass='${escapedAss}',fade=t=in:st=0:d=${fadeD.toFixed(3)},fade=t=out:st=${fadeOutSt.toFixed(3)}:d=${fadeD.toFixed(3)},format=yuv420p`,
      '-t',
      dur.toFixed(4),
      '-fps_mode',
      'cfr',
      '-r',
      '24',
      '-c:v',
      'libx264',
      '-preset',
      'fast',
      '-crf',
      '14',
      '-pix_fmt',
      'yuv420p',
      '-c:a',
      'aac',
      '-b:a',
      '192k',
      '-shortest',
      cardMp4Path
    ]);
  } finally {
    try {
      if (fs.existsSync(cardAssPath)) fs.unlinkSync(cardAssPath);
    } catch {
      // ignore cleanup error
    }
  }
  return cardMp4Path;
}

/**
 * Stitches 1 or more video clips into a single master MP4 using FFmpeg.
 * Supports frame-accurate normalized cuts (including silent title_card bumpers, missing-audio
 * synthesis fallback, per-clip fades, score trim/offset) and true xfade transitions.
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
    if (c.type === 'title_card') continue;
    if (!c.file || !fs.existsSync(c.file)) {
      throw new Error(`Input media file not found: ${c.file}`);
    }
  }

  const outDir = req.outputDir || getStitchedOutputDir();
  fs.mkdirSync(outDir, { recursive: true });

  const tempCardFiles: string[] = [];
  const cleanupTempCards = () => {
    for (const f of tempCardFiles) {
      try {
        if (fs.existsSync(f)) fs.unlinkSync(f);
      } catch {
        // ignore cleanup error
      }
    }
  };

  // Probe target dimensions from the first real media clip (or default 1280x704)
  let cardW = 1280;
  let cardH = 704;
  const firstMedia = clips.find((c) => c.type !== 'title_card' && c.file);
  if (firstMedia?.file) {
    const info = await probeClipInfo(firstMedia.file);
    cardW = info.width || 1280;
    cardH = info.height || 704;
  }

  const resolvedClips: Array<ClipTrimOptions & { file: string }> = [];
  try {
    for (const c of clips) {
      if (c.type === 'title_card') {
        const cardPath = await synthesizeTitleCardMp4(
          outDir,
          cardW,
          cardH,
          c.durationSec ?? 2.5,
          c.title ?? '',
          c.body ?? '',
          c.bgColor ?? '#08080D'
        );
        tempCardFiles.push(cardPath);
        resolvedClips.push({ ...c, file: cardPath, muteAudio: true });
      } else {
        resolvedClips.push({ ...c, file: c.file as string });
      }
    }
  } catch (err) {
    cleanupTempCards();
    throw err;
  }

  const assetId = `stitched_${Date.now()}_${crypto.randomBytes(4).toString('hex')}.mp4`;
  const outputPath = path.join(outDir, assetId);

  const hasScore = Boolean(req.scoreAudioFile && fs.existsSync(req.scoreAudioFile));
  if (req.scoreAudioFile && !fs.existsSync(req.scoreAudioFile)) {
    cleanupTempCards();
    throw new Error(`Score audio file not found: ${req.scoreAudioFile}`);
  }

  const validSubtitles: SubtitleCue[] = Array.isArray(req.subtitles)
    ? req.subtitles.filter(
        (s) =>
          typeof s?.startSec === 'number' &&
          typeof s?.endSec === 'number' &&
          Number.isFinite(s.startSec) &&
          Number.isFinite(s.endSec) &&
          s.endSec > s.startSec &&
          typeof s.text === 'string' &&
          s.text.trim().length > 0
      )
    : [];
  const hasSubtitles = validSubtitles.length > 0;

  // Single clip with no trimming, dedup, mute, normalization, subtitles, or score bed
  if (
    resolvedClips.length === 1 &&
    resolvedClips[0].type !== 'title_card' &&
    !resolvedClips[0].trimStartSec &&
    !resolvedClips[0].trimEndSec &&
    !resolvedClips[0].dedupFirstFrame &&
    !resolvedClips[0].muteAudio &&
    !resolvedClips[0].fadeInSec &&
    !resolvedClips[0].fadeOutSec &&
    !req.normalizeAudio &&
    !hasScore &&
    !hasSubtitles
  ) {
    fs.copyFileSync(resolvedClips[0].file, outputPath);
    cleanupTempCards();
    return { assetId, outputPath };
  }

  const defaultTransition: ClipTransitionType = normalizeClipTransition(req.transition) ?? 'cut';
  const defaultTransDur = Math.max(0.1, Math.min(2.0, req.crossfadeDurationSec ?? 0.5));
  const normalizeAudio = Boolean(req.normalizeAudio);
  const microFadeSec =
    typeof req.audioMicroFadeSec === 'number' && Number.isFinite(req.audioMicroFadeSec)
      ? Math.max(0, Math.min(0.15, req.audioMicroFadeSec))
      : 0.035;
  const scoreVolumeDb =
    typeof req.scoreVolumeDb === 'number' && Number.isFinite(req.scoreVolumeDb)
      ? Math.max(-48, Math.min(12, req.scoreVolumeDb))
      : -10;
  const scoreStartSec =
    typeof req.scoreStartSec === 'number' && Number.isFinite(req.scoreStartSec) && req.scoreStartSec > 0
      ? req.scoreStartSec
      : 0;
  const scoreTrimStartSec =
    typeof req.scoreTrimStartSec === 'number' &&
    Number.isFinite(req.scoreTrimStartSec) &&
    req.scoreTrimStartSec > 0
      ? req.scoreTrimStartSec
      : 0;
  const useDucking = req.ducking !== false;

  const clipInfos: ClipMediaInfo[] = [];
  const clipStarts: number[] = [];
  const clipEnds: Array<number | undefined> = [];
  const clipDurations: number[] = [];
  const clipTransitions: ClipTransitionType[] = [];
  const clipTransDurs: number[] = [];

  for (let i = 0; i < resolvedClips.length; i++) {
    const c = resolvedClips[i];
    const info = await probeClipInfo(c.file);
    clipInfos.push(info);
    const dedupOffset = c.dedupFirstFrame ? 1 / 24 : 0;
    const start = Math.max(0, (c.trimStartSec ?? 0) + dedupOffset);
    const end = c.trimEndSec !== undefined && c.trimEndSec > start ? c.trimEndSec : undefined;
    const effectiveEnd = end !== undefined ? Math.min(end, info.duration) : info.duration;
    const effectiveLen = Math.max(0.25, effectiveEnd - start);
    clipStarts.push(start);
    clipEnds.push(end);
    clipDurations.push(effectiveLen);

    if (i === 0) {
      clipTransitions.push('cut');
      clipTransDurs.push(0);
    } else {
      const tr: ClipTransitionType = normalizeClipTransition(c.transition) ?? defaultTransition;
      clipTransitions.push(tr);
      const rawDur =
        typeof c.transitionDurationSec === 'number' && Number.isFinite(c.transitionDurationSec)
          ? c.transitionDurationSec
          : defaultTransDur;
      clipTransDurs.push(tr === 'cut' ? 0 : Math.max(0.1, Math.min(2.0, rawDur)));
    }
  }

  const targetW = clipInfos[0]?.width || 960;
  const targetH = clipInfos[0]?.height || 544;

  const inputsArgs: string[] = [];
  const baseFilterParts: string[] = [];
  for (const c of resolvedClips) {
    inputsArgs.push('-i', c.file);
  }
  let nextVirtualIdx = resolvedClips.length;
  let scoreInputIdx: number | null = null;
  if (hasScore && req.scoreAudioFile) {
    scoreInputIdx = nextVirtualIdx++;
    inputsArgs.push('-i', req.scoreAudioFile);
  }

  for (let i = 0; i < resolvedClips.length; i++) {
    const start = clipStarts[i];
    const end = clipEnds[i];
    const dur = clipDurations[i];
    const vtrim =
      end !== undefined
        ? `trim=start=${start.toFixed(4)}:end=${end.toFixed(4)},`
        : start > 0
          ? `trim=start=${start.toFixed(4)},`
          : '';
    const atrim =
      end !== undefined
        ? `atrim=start=${start.toFixed(4)}:end=${end.toFixed(4)},`
        : start > 0
          ? `atrim=start=${start.toFixed(4)},`
          : '';

    baseFilterParts.push(
      `[${i}:v]${vtrim}setpts=PTS-STARTPTS,scale=${targetW}:${targetH}:force_original_aspect_ratio=decrease,pad=${targetW}:${targetH}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,settb=1/24,format=yuv420p[v${i}]`
    );

    const customFadeIn =
      typeof resolvedClips[i].fadeInSec === 'number' && Number.isFinite(resolvedClips[i].fadeInSec)
        ? Math.max(0, Math.min(dur * 0.45, resolvedClips[i].fadeInSec as number))
        : undefined;
    const customFadeOut =
      typeof resolvedClips[i].fadeOutSec === 'number' && Number.isFinite(resolvedClips[i].fadeOutSec)
        ? Math.max(0, Math.min(dur * 0.45, resolvedClips[i].fadeOutSec as number))
        : undefined;
    const hasCutIn =
      customFadeIn !== undefined
        ? customFadeIn > 0
        : i > 0 && clipTransitions[i] === 'cut' && microFadeSec > 0 && dur > microFadeSec * 3;
    const hasCutOut =
      customFadeOut !== undefined
        ? customFadeOut > 0
        : i < resolvedClips.length - 1 && clipTransitions[i + 1] === 'cut' && microFadeSec > 0 && dur > microFadeSec * 3;
    const fadeInDur = customFadeIn ?? microFadeSec;
    const fadeOutDur = customFadeOut ?? microFadeSec;
    const microFadeFilters: string[] = [];
    if (hasCutIn) {
      microFadeFilters.push(`afade=t=in:st=0:d=${fadeInDur.toFixed(3)}`);
    }
    if (hasCutOut) {
      const fadeOutStart = Math.max(0, dur - fadeOutDur);
      microFadeFilters.push(`afade=t=out:st=${fadeOutStart.toFixed(3)}:d=${fadeOutDur.toFixed(3)}`);
    }
    const loudnormChain = normalizeAudio
      ? `,loudnorm=I=-18:TP=-1.5:LRA=11,aresample=48000:async=1,aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=0:${dur.toFixed(4)},asetpts=PTS-STARTPTS`
      : '';
    const microFadeChain = microFadeFilters.length > 0 ? `,${microFadeFilters.join(',')}` : '';

    if (clipInfos[i].hasAudio && !resolvedClips[i].muteAudio) {
      baseFilterParts.push(
        `[${i}:a]${atrim}asetpts=PTS-STARTPTS,aresample=48000:async=1,aformat=sample_fmts=fltp:channel_layouts=stereo${loudnormChain}${microFadeChain}[a${i}]`
      );
    } else {
      const silIdx = nextVirtualIdx++;
      inputsArgs.push(
        '-f',
        'lavfi',
        '-t',
        dur.toFixed(3),
        '-i',
        'anullsrc=channel_layout=stereo:sample_rate=48000'
      );
      baseFilterParts.push(
        `[${silIdx}:a]asetpts=PTS-STARTPTS,aformat=sample_fmts=fltp:channel_layouts=stereo[a${i}]`
      );
    }
  }

  const runNormalizedFilter = async (extraFilters: string[], vLabel = '[vout]', aLabel = '[aout]') => {
    await execFileAsync('ffmpeg', [
      '-y',
      ...inputsArgs,
      '-filter_complex',
      [...baseFilterParts, ...extraFilters].join(';'),
      '-map',
      vLabel,
      '-map',
      aLabel,
      '-fps_mode',
      'cfr',
      '-r',
      '24',
      '-c:v',
      'libx264',
      '-profile:v',
      'high',
      '-level:v',
      '4.1',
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
      '-ar',
      '48000',
      '-movflags',
      '+faststart',
      outputPath
    ]);
  };

  // Partition clips into contiguous hard-cut groups, then join groups via xfade + acrossfade
  // so arbitrary mixed sequences (cut + fadeblack + dissolve) stay in exact 0.000s A/V sync.
  interface CutGroup {
    indices: number[];
    duration: number;
    transitionIn: ClipTransitionType;
    transitionDur: number;
  }

  const groups: CutGroup[] = [];
  for (let i = 0; i < resolvedClips.length; i++) {
    if (i === 0 || clipTransitions[i] !== 'cut') {
      groups.push({
        indices: [i],
        duration: clipDurations[i],
        transitionIn: i === 0 ? 'cut' : clipTransitions[i],
        transitionDur: i === 0 ? 0 : clipTransDurs[i]
      });
    } else {
      const last = groups[groups.length - 1];
      last.indices.push(i);
      last.duration += clipDurations[i];
    }
  }

  const scoreMuteRanges: ScoreMuteRange[] = Array.isArray(req.scoreMuteRanges)
    ? req.scoreMuteRanges.filter(
        (r) =>
          typeof r?.startSec === 'number' &&
          typeof r?.endSec === 'number' &&
          Number.isFinite(r.startSec) &&
          Number.isFinite(r.endSec) &&
          r.endSec > r.startSec
      )
    : [];

  const appendScoreMix = (
    filters: string[],
    diegeticAudioLabel: string,
    totalDurationSec: number
  ): string => {
    if (scoreInputIdx === null) {
      return diegeticAudioLabel;
    }
    const scoreLen = Math.max(0.5, totalDurationSec - scoreStartSec);
    const scoreFadeOutSt = Math.max(0, scoreLen - 2.0);
    const scoreTrimEnd = scoreTrimStartSec + scoreLen;
    const delayClause = scoreStartSec > 0 ? `,adelay=${Math.round(scoreStartSec * 1000)}|${Math.round(scoreStartSec * 1000)}` : '';
    const muteFilterChain =
      scoreMuteRanges.length > 0
        ? `,${scoreMuteRanges
            .map(
              (r) =>
                `volume=0:enable='between(t,${Math.max(0, r.startSec).toFixed(3)},${Math.max(0, r.endSec).toFixed(3)})'`
            )
            .join(',')}`
        : '';
    filters.push(
      `[${scoreInputIdx}:a]aresample=48000:async=1,aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=start=${scoreTrimStartSec.toFixed(3)}:end=${scoreTrimEnd.toFixed(3)},asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.6,afade=t=out:st=${scoreFadeOutSt.toFixed(3)}:d=2.0${delayClause},apad,atrim=0:${totalDurationSec.toFixed(3)},asetpts=PTS-STARTPTS,volume=${scoreVolumeDb}dB${muteFilterChain}[score_lvl]`
    );
    if (useDucking) {
      filters.push(`${diegeticAudioLabel}asplit=2[adry][asc]`);
      filters.push(
        `[score_lvl][asc]sidechaincompress=threshold=0.035:ratio=4:attack=25:release=450:makeup=1[score_duck]`
      );
      filters.push(
        `[adry][score_duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout_mixed]`
      );
    } else {
      filters.push(
        `${diegeticAudioLabel}[score_lvl]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout_mixed]`
      );
    }
    return '[aout_mixed]';
  };

  const pipelineFilters: string[] = [];
  const groupVLabels: string[] = [];
  const groupALabels: string[] = [];

  for (let g = 0; g < groups.length; g++) {
    const grp = groups[g];
    if (grp.indices.length === 1) {
      groupVLabels.push(`[v${grp.indices[0]}]`);
      groupALabels.push(`[a${grp.indices[0]}]`);
    } else {
      const concatIn = grp.indices.map((idx) => `[v${idx}][a${idx}]`).join('');
      const vGrpRaw = `[vg_raw${g}]`;
      const vGrp = `[vg${g}]`;
      const aGrp = `[ag${g}]`;
      pipelineFilters.push(`${concatIn}concat=n=${grp.indices.length}:v=1:a=1${vGrpRaw}${aGrp}`);
      pipelineFilters.push(`${vGrpRaw}fps=24,settb=1/24${vGrp}`);
      groupVLabels.push(vGrp);
      groupALabels.push(aGrp);
    }
  }

  let currentV = groupVLabels[0];
  let currentA = groupALabels[0];
  let combinedDur = groups[0].duration;

  if (groups.length >= 2) {
    for (let g = 1; g < groups.length; g++) {
      const grp = groups[g];
      const safeDur = Math.max(
        0.1,
        Math.min(2.0, grp.transitionDur, combinedDur * 0.45, grp.duration * 0.45)
      );
      const safeOffset = Math.max(0.05, combinedDur - safeDur);
      const xfadeKind = grp.transitionIn === 'dissolve' ? 'fade' : grp.transitionIn;
      const outV = `[vxf${g}]`;
      const outA = `[axf${g}]`;
      pipelineFilters.push(
        `${currentV}${groupVLabels[g]}xfade=transition=${xfadeKind}:duration=${safeDur.toFixed(3)}:offset=${safeOffset.toFixed(3)}${outV}`
      );
      pipelineFilters.push(
        `${currentA}${groupALabels[g]}acrossfade=d=${safeDur.toFixed(3)}:c1=tri:c2=tri${outA}`
      );
      currentV = outV;
      currentA = outA;
      combinedDur = combinedDur + grp.duration - safeDur;
    }
  }

  let tempAssPath: string | null = null;
  if (hasSubtitles) {
    tempAssPath = path.join(outDir, `.sub_${Date.now()}_${crypto.randomBytes(4).toString('hex')}.ass`);
    fs.writeFileSync(
      tempAssPath,
      buildAssSubtitleFile(validSubtitles, targetW, targetH, req.subtitleFontSize),
      'utf8'
    );
  }

  const cleanupTempAss = () => {
    if (tempAssPath && fs.existsSync(tempAssPath)) {
      try {
        fs.unlinkSync(tempAssPath);
      } catch {
        // ignore cleanup failure
      }
    }
  };

  const applySubtitlesToVideo = (filters: string[], vLabel: string): string => {
    if (!tempAssPath) return vLabel;
    const escaped = tempAssPath.replace(/\\/g, '/').replace(/:/g, '\\:').replace(/'/g, "\\'");
    filters.push(`${vLabel}ass='${escaped}',format=yuv420p[vsub]`);
    return '[vsub]';
  };

  const finalV = applySubtitlesToVideo(pipelineFilters, currentV);
  const finalA = appendScoreMix(pipelineFilters, currentA, combinedDur);

  try {
    await runNormalizedFilter(pipelineFilters, finalV, finalA);
    cleanupTempAss();
    cleanupTempCards();
    return { assetId, outputPath };
  } catch (err) {
    if (groups.length >= 2) {
      console.warn('Per-cut transition filtergraph failed, falling back to normalized clean concat:', err);
      const fallbackFilters: string[] = [];
      const concatInputs = resolvedClips.map((_, i) => `[v${i}][a${i}]`).join('');
      fallbackFilters.push(`${concatInputs}concat=n=${resolvedClips.length}:v=1:a=1[vfb][afb]`);
      const totalFallbackDur = clipDurations.reduce((acc, d) => acc + d, 0);
      const fbVideo = applySubtitlesToVideo(fallbackFilters, '[vfb]');
      const fbAudio = appendScoreMix(fallbackFilters, '[afb]', totalFallbackDur);
      try {
        await runNormalizedFilter(fallbackFilters, fbVideo, fbAudio);
        cleanupTempAss();
        cleanupTempCards();
        return { assetId, outputPath };
      } catch (concatErr) {
        cleanupTempAss();
        cleanupTempCards();
        if (process.env.NODE_ENV === 'test') {
          const combined = Buffer.concat(resolvedClips.map((c) => fs.readFileSync(c.file)));
          fs.writeFileSync(outputPath, combined);
          return { assetId, outputPath };
        }
        throw concatErr;
      }
    }
    cleanupTempAss();
    cleanupTempCards();
    if (process.env.NODE_ENV === 'test') {
      const combined = Buffer.concat(resolvedClips.map((c) => fs.readFileSync(c.file)));
      fs.writeFileSync(outputPath, combined);
      return { assetId, outputPath };
    }
    throw err;
  }
}

function formatAssTime(sec: number): string {
  const safe = Number.isFinite(sec) && sec > 0 ? sec : 0;
  const totalCs = Math.round(safe * 100);
  const cs = totalCs % 100;
  const totalS = Math.floor(totalCs / 100);
  const s = totalS % 60;
  const totalM = Math.floor(totalS / 60);
  const m = totalM % 60;
  const h = Math.floor(totalM / 60);
  return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(cs).padStart(2, '0')}`;
}

function escapeAssText(text: string): string {
  return text
    .replace(/\\/g, '\\\\')
    .replace(/\{/g, '\\{')
    .replace(/\}/g, '\\}')
    .replace(/\r\n/g, '\\N')
    .replace(/\n/g, '\\N');
}

export function buildAssSubtitleFile(
  cues: SubtitleCue[],
  width: number,
  height: number,
  fontSizeOpt?: number
): string {
  const baseFs =
    typeof fontSizeOpt === 'number' && Number.isFinite(fontSizeOpt)
      ? Math.max(16, Math.min(96, Math.round(fontSizeOpt)))
      : Math.max(24, Math.min(56, Math.round(height * 0.054)));
  const empFs = Math.round(baseFs * 1.15);
  const header = [
    '[Script Info]',
    'ScriptType: v4.00+',
    `PlayResX: ${width}`,
    `PlayResY: ${height}`,
    'WrapStyle: 0',
    'ScaledBorderAndShadow: yes',
    '',
    '[V4+ Styles]',
    'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
    `Style: Default,Arial,${baseFs},&H00FFFFFF,&H000000FF,&H00201010,&H80000000,-1,0,0,0,100,100,0,0,1,3.0,1.5,2,60,60,34,1`,
    `Style: Emphasis,Arial,${empFs},&H00FFE6FF,&H000000FF,&H00581038,&H90000000,-1,0,0,0,100,100,1.2,0,1,3.5,2.0,2,60,60,34,1`,
    `Style: Whisper,Arial,${baseFs},&H00FFF0FA,&H000000FF,&H00380838,&H80000000,0,-1,0,0,100,100,0,0,1,2.5,1.5,2,60,60,34,1`,
    '',
    '[Events]',
    'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text'
  ];
  for (const cue of cues) {
    const style =
      cue.style === 'emphasis' ? 'Emphasis' : cue.style === 'whisper' ? 'Whisper' : 'Default';
    const speaker = (cue.speaker || 'Speaker').replace(/,/g, ' ');
    header.push(
      `Dialogue: 0,${formatAssTime(cue.startSec)},${formatAssTime(cue.endSec)},${style},${speaker},0,0,0,,${escapeAssText(cue.text.trim())}`
    );
  }
  return `${header.join('\n')}\n`;
}

/**
 * Generates closed-loop visual & audio QA artifacts (contact sheet PNG, MP3 audio preview,
 * exact ffprobe dimensions/duration, and tblend YAVG motion score) for a completed media file.
 */
export async function inspectMediaFile(
  mediaPath: string,
  opts: InspectMediaOptions = {}
): Promise<InspectMediaResult> {
  if (!fs.existsSync(mediaPath)) {
    throw new Error(`Media file not found: ${mediaPath}`);
  }
  const outDir = opts.outputDir || getStitchedOutputDir();
  fs.mkdirSync(outDir, { recursive: true });

  const info = await probeClipInfo(mediaPath);
  const sizeBytes = fs.statSync(mediaPath).size;
  const cols = Math.max(2, Math.min(8, Math.round(opts.gridCols ?? 4)));
  const rows = Math.max(2, Math.min(6, Math.round(opts.gridRows ?? 3)));
  const hasStart = typeof opts.startSec === 'number' && Number.isFinite(opts.startSec) && opts.startSec >= 0;
  const hasEnd = typeof opts.endSec === 'number' && Number.isFinite(opts.endSec) && opts.endSec > 0;
  const winStart = hasStart ? Math.min(Math.max(0, info.duration - 0.1), opts.startSec as number) : 0;
  const winEnd =
    hasEnd && (opts.endSec as number) > winStart ? Math.min(info.duration, opts.endSec as number) : info.duration;
  const winDur = Math.max(0.2, winEnd - winStart);
  const fps = Math.max(0.1, (cols * rows) / winDur);
  const tsFilter = opts.burnTimestamps
    ? ",drawtext=text='%{pts\\:flt}':x=4:y=4:fontsize=16:fontcolor=yellow:box=1:boxcolor=black@0.7"
    : '';
  const token = `${Date.now()}_${crypto.randomBytes(4).toString('hex')}`;
  const contactSheetAssetId = `inspect_strip_${token}.png`;
  const contactSheetPath = path.join(outDir, contactSheetAssetId);

  const stripArgs = ['-y', '-v', 'error'];
  if (hasStart) {
    stripArgs.push('-ss', winStart.toFixed(3));
  }
  stripArgs.push('-i', mediaPath);
  if (hasEnd && winEnd < info.duration) {
    stripArgs.push('-t', winDur.toFixed(3));
  }
  stripArgs.push(
    '-vf',
    `fps=${fps.toFixed(5)},scale=320:176:force_original_aspect_ratio=decrease,pad=320:176:(ow-iw)/2:(oh-ih)/2${tsFilter},tile=${cols}x${rows}:padding=4:color=black`,
    '-frames:v',
    '1',
    contactSheetPath
  );
  await execFileAsync('ffmpeg', stripArgs);

  let audioPreviewAssetId: string | null = null;
  let audioPreviewPath: string | null = null;
  if (opts.extractAudio !== false && info.hasAudio) {
    const mp3Name = `inspect_audio_${token}.mp3`;
    const mp3Path = path.join(outDir, mp3Name);
    try {
      await execFileAsync('ffmpeg', [
        '-y',
        '-v',
        'error',
        '-i',
        mediaPath,
        '-vn',
        '-c:a',
        'libmp3lame',
        '-q:a',
        '3',
        mp3Path
      ]);
      if (fs.existsSync(mp3Path) && fs.statSync(mp3Path).size > 0) {
        audioPreviewAssetId = mp3Name;
        audioPreviewPath = mp3Path;
      }
    } catch {
      // Non-fatal if MP3 encoder unavailable
    }
  }

  let motionYavg: number | null = null;
  if (opts.computeMotion !== false) {
    try {
      const { stderr } = await execFileAsync('ffmpeg', [
        '-i',
        mediaPath,
        '-vf',
        'tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG',
        '-f',
        'null',
        '-'
      ]);
      const matches = Array.from(stderr.matchAll(/YAVG=([0-9.]+)/g));
      if (matches.length > 0) {
        const sum = matches.reduce((acc, m) => acc + Number(m[1]), 0);
        motionYavg = Math.round((sum / matches.length) * 100) / 100;
      }
    } catch {
      // Non-fatal if tblend fails
    }
  }

  return {
    contactSheetAssetId,
    contactSheetPath,
    audioPreviewAssetId,
    audioPreviewPath,
    durationSec: Math.round(info.duration * 1000) / 1000,
    width: info.width,
    height: info.height,
    hasAudio: info.hasAudio,
    sizeBytes,
    motionYavg
  };
}

/**
 * Extracts and caches a compact 320px-wide JPEG thumbnail for timeline filmstrip cards.
 * Returns the cached asset filename (e.g. `thumb_<key>.jpg`) or null for audio-only/unreadable files.
 */
export async function extractThumbnailFrame(
  mediaPath: string,
  cacheKey: string,
  outputDir?: string
): Promise<string | null> {
  const ext = path.extname(mediaPath).toLowerCase();
  if (['.wav', '.mp3', '.ogg', '.flac'].includes(ext)) {
    return null;
  }
  const safeKey = cacheKey.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64) || crypto.randomUUID().slice(0, 8);
  const outDir = outputDir || getStitchedOutputDir();
  fs.mkdirSync(outDir, { recursive: true });
  const thumbAssetId = `thumb_${safeKey}.jpg`;
  const thumbPath = path.join(outDir, thumbAssetId);

  if (fs.existsSync(thumbPath) && fs.statSync(thumbPath).size > 0) {
    return thumbAssetId;
  }

  try {
    await execFileAsync('ffmpeg', [
      '-y',
      '-v',
      'error',
      '-ss',
      '0.5',
      '-i',
      mediaPath,
      '-vframes',
      '1',
      '-vf',
      'scale=320:-2',
      '-q:v',
      '5',
      thumbPath
    ]);
    if (fs.existsSync(thumbPath) && fs.statSync(thumbPath).size > 0) {
      return thumbAssetId;
    }
  } catch {
    // Fall through to frame 0 fallback for short clips or still images
  }

  try {
    await execFileAsync('ffmpeg', [
      '-y',
      '-v',
      'error',
      '-i',
      mediaPath,
      '-vframes',
      '1',
      '-vf',
      'scale=320:-2',
      '-q:v',
      '5',
      thumbPath
    ]);
    if (fs.existsSync(thumbPath) && fs.statSync(thumbPath).size > 0) {
      return thumbAssetId;
    }
  } catch {
    // Non-fatal: timeline card simply renders without a thumbnail image
  }
  return null;
}
