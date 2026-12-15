import { SAFETENSORS_MODEL_CATALOG } from '@rti/protocol';
import { TakeRecord } from './db.js';

export interface TimelineShotItem {
  index: number;
  take_id: string;
  label: string;
  prompt: string;
  status: string;
  image: string | null;
  asset_url: string | null;
  thumbnail_url: string | null;
  duration_sec: number | null;
  start_sec: number;
  end_sec: number;
  width: number | null;
  height: number | null;
  has_audio: boolean;
  progress: number;
  step: number | null;
  total_steps: number | null;
  stage: string | null;
  elapsed_seconds: number;
  eta_seconds: number | null;
  created_at: number;
  trim_start?: number;
  trim_end?: number;
}

export interface WidgetOptions {
  baseUrl?: string;
  takes?: TakeRecord[];
  selectedTakeIds?: string[];
  defaultPrompt?: string;
  defaultLabel?: string;
  defaultModelId?: string;
  firstFramePath?: string;
  referenceImagePath?: string;
  referenceAudioPath?: string;
  aspectRatio?: string;
  cameraMovement?: string;
  durationSec?: number;
  take?: TakeRecord | null;
  runnerId?: string;
  timelineTitle?: string;
  timelineTransition?: 'cut' | 'crossfade';
  timelineCrossfadeSec?: number;
  timelineShots?: TimelineShotItem[];
}

function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function safeJsonForScript(value: unknown): string {
  return JSON.stringify(value)
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

const VALID_BADGE_STATUSES = new Set(['pending', 'queued', 'generating', 'completed', 'failed', 'cancelled']);

function sanitizeBadgeStatus(status: string | undefined | null): string {
  const s = String(status || '').trim().toLowerCase();
  return VALID_BADGE_STATUSES.has(s) ? s : 'pending';
}

function clampProgressPct(progress: number | undefined | null): number {
  const n = typeof progress === 'number' && Number.isFinite(progress) ? progress : 0;
  return Math.max(0, Math.min(100, Math.round(n)));
}

function isCatalogModelSelected(modelId: string, defaultModelId: string): boolean {
  if (modelId === defaultModelId) return true;
  if (defaultModelId === 'minimax-h3' && modelId === 'minimax-h3-fl2va-int8.safetensors') return true;
  if (defaultModelId.includes('pi-4step-dwd') && modelId.includes('pi-4step-dwd')) return true;
  if (
    (defaultModelId.includes('pi-2step-dwd') ||
      (defaultModelId.includes('pi-h3') && !defaultModelId.includes('4step'))) &&
    modelId.includes('pi-2step-dwd')
  ) {
    return true;
  }
  if (defaultModelId.includes('ref2va') && modelId.includes('ref2va')) return true;
  if (defaultModelId.includes('fl2va') && modelId.includes('fl2va')) return true;
  return false;
}

export function renderTakeConfigWidget(opts: WidgetOptions = {}): string {
  const baseUrl = opts.baseUrl || '';
  const defaultPrompt = opts.defaultPrompt || '';
  const defaultLabel = opts.defaultLabel || 'Take 1';
  const defaultModelId = opts.defaultModelId || 'minimax-h3-fl2va-int8.safetensors';
  const firstFramePath = opts.firstFramePath || '';
  const refImg = opts.referenceImagePath || '';
  const refAud = opts.referenceAudioPath || '';
  const initialDuration = opts.durationSec || 6;
  const initialAspect = opts.aspectRatio || '16:9';

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RTI — Take Configuration Widget</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0d14;
      --panel: #131722;
      --panel-2: #1a2030;
      --border: #283046;
      --accent: #6366f1;
      --accent-hover: #818cf8;
      --cyan: #38bdf8;
      --emerald: #10b981;
      --text: #f3f4f6;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .card {
      max-width: 860px;
      margin: 0 auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 26px;
      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.45);
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 20px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }
    .header-left {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .header h2 {
      margin: 0;
      font-size: 19px;
      font-weight: 700;
    }
    .badge {
      font-size: 11px;
      padding: 3px 9px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.14);
      color: var(--emerald);
      border: 1px solid rgba(16, 185, 129, 0.35);
      font-weight: 600;
      letter-spacing: 0.03em;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-bottom: 16px;
    }
    @media (max-width: 680px) {
      .grid-2 { grid-template-columns: 1fr; }
    }
    label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    input, select, textarea {
      width: 100%;
      padding: 10px 14px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      font-size: 13px;
      font-family: inherit;
    }
    input:focus, select:focus, textarea:focus {
      outline: none;
      border-color: var(--cyan);
      box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2);
    }
    textarea { min-height: 96px; resize: vertical; line-height: 1.45; }
    
    /* Pills group */
    .pills-group {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
    }
    .pill {
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--muted);
      padding: 7px 14px;
      border-radius: 8px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .pill:hover {
      border-color: var(--cyan);
      color: var(--text);
    }
    .pill.active {
      background: rgba(56, 189, 248, 0.15);
      border-color: var(--cyan);
      color: var(--cyan);
      box-shadow: 0 0 10px rgba(56, 189, 248, 0.25);
    }

    /* Dropzones */
    .dropzone-container {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-bottom: 16px;
    }
    @media (max-width: 680px) {
      .dropzone-container { grid-template-columns: 1fr; }
    }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 10px;
      padding: 16px;
      text-align: center;
      background: rgba(20, 24, 36, 0.5);
      cursor: pointer;
      transition: all 0.2s ease;
      position: relative;
    }
    .dropzone:hover, .dropzone.dragover {
      border-color: var(--accent);
      background: rgba(99, 102, 241, 0.08);
    }
    .dropzone-icon {
      font-size: 24px;
      margin-bottom: 4px;
    }
    .dropzone-text {
      font-size: 12px;
      color: var(--muted);
    }
    .dropzone-filename {
      font-size: 11px;
      font-family: monospace;
      color: var(--cyan);
      margin-top: 6px;
      word-break: break-all;
    }
    .file-input { display: none; }

    .first-frame-banner {
      background: rgba(99, 102, 241, 0.12);
      border: 1px solid rgba(99, 102, 241, 0.35);
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 13px;
    }

    .actions {
      display: flex;
      justify-content: flex-end;
      gap: 12px;
      margin-top: 20px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
    }
    .btn-submit {
      background: linear-gradient(135deg, var(--accent) 0%, #4f46e5 100%);
      color: white;
      border: none;
      padding: 11px 22px;
      border-radius: 9px;
      font-weight: 700;
      cursor: pointer;
      font-size: 14px;
      box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
      transition: all 0.15s ease;
    }
    .btn-submit:hover {
      background: linear-gradient(135deg, var(--accent-hover) 0%, var(--accent) 100%);
      transform: translateY(-1px);
    }
    .status-msg {
      margin-top: 14px;
      font-size: 13px;
      color: var(--muted);
      padding: 10px 14px;
      border-radius: 8px;
      background: var(--panel-2);
      display: none;
    }
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div class="header-left">
        <h2>Configure &amp; Dispatch Take</h2>
        <span class="badge">ONLY .safetensors</span>
      </div>
      <span style="font-size: 12px; color: var(--muted);">Local GPU Control Plane</span>
    </div>

    <form id="takeForm">
      ${
        firstFramePath
          ? `<div class="first-frame-banner">
              <div>
                <strong>🎬 Shot Extension Active:</strong> Continuing from previous take's last frame (<code style="color:var(--cyan);">${escapeHtml(
                  firstFramePath
                )}</code>)
              </div>
              <button type="button" onclick="clearFirstFrame()" style="background:none;border:none;color:#f87171;cursor:pointer;font-size:12px;">✕ Remove</button>
            </div>`
          : ''
      }
      <input type="hidden" id="firstFramePath" value="${escapeHtml(firstFramePath)}" />

      <div class="grid-2">
        <div>
          <label for="label">Shot Title</label>
          <input id="label" name="label" value="${escapeHtml(defaultLabel)}" required />
        </div>
        <div>
          <label for="preset">Model Checkpoint (.safetensors only)</label>
          <select id="preset" name="preset">
            ${SAFETENSORS_MODEL_CATALOG.map((m) => {
              const selectedAttr = isCatalogModelSelected(m.model_id, defaultModelId) ? ' selected' : '';
              const recTag = m.recommended ? ' [Recommended]' : '';
              return `<option value="${escapeHtml(m.model_id)}"${selectedAttr}>${escapeHtml(m.family)}${escapeHtml(recTag)} (.safetensors)</option>`;
            }).join('\n            ')}
          </select>
        </div>
      </div>

      <!-- Aspect Ratio Pills -->
      <label>Aspect Ratio Framing</label>
      <div class="pills-group" id="aspectPills">
        <button type="button" class="pill ${initialAspect === '16:9' ? 'active' : ''}" data-val="16:9">📺 16:9 Cinema / Widescreen</button>
        <button type="button" class="pill ${initialAspect === '9:16' ? 'active' : ''}" data-val="9:16">📱 9:16 Vertical Reel / TikTok</button>
        <button type="button" class="pill ${initialAspect === '1:1' ? 'active' : ''}" data-val="1:1">⬛ 1:1 Square Anime Cel</button>
        <button type="button" class="pill ${initialAspect === '2.39:1' ? 'active' : ''}" data-val="2.39:1">🎬 2.39:1 Anamorphic Scope</button>
      </div>
      <input type="hidden" id="aspectRatio" value="${escapeHtml(initialAspect)}" />

      <!-- Camera Movement Controls -->
      <label>Camera Direction &amp; Framing</label>
      <div class="pills-group" id="cameraPills">
        <button type="button" class="pill active" data-val="static">🎥 Static Hero Focus</button>
        <button type="button" class="pill" data-val="pan_right">↔️ Slow Cinematic Pan</button>
        <button type="button" class="pill" data-val="zoom_in">🔍 Dramatic Push-In (Zoom)</button>
        <button type="button" class="pill" data-val="tracking">⚡ Dynamic Action Tracking</button>
      </div>
      <input type="hidden" id="cameraMovement" value="static" />

      <!-- Duration Pills -->
      <label>Clip Duration (5s–15s Configurable)</label>
      <div class="pills-group" id="durationPills">
        <button type="button" class="pill ${initialDuration === 5 ? 'active' : ''}" data-val="5">⏱️ 5 Seconds (Standard)</button>
        <button type="button" class="pill ${initialDuration === 8 ? 'active' : ''}" data-val="8">⏱️ 8 Seconds (Multi-Beat)</button>
        <button type="button" class="pill ${initialDuration === 10 ? 'active' : ''}" data-val="10">⏱️ 10 Seconds (Extended)</button>
        <button type="button" class="pill ${initialDuration === 15 ? 'active' : ''}" data-val="15">⏱️ 15 Seconds (Feature Take)</button>
      </div>
      <input type="hidden" id="durationSec" value="${initialDuration}" />

      <!-- Director Prompt -->
      <div style="margin-bottom: 16px;">
        <label for="prompt">Director Choreography Prompt (Use "Act 1: ... -> Act 2: ... -> Act 3: ..." for Multi-Beat Scenes)</label>
        <textarea id="prompt" name="prompt" placeholder="Act 1: Waist-up speaker delivers dialogue -> Act 2: Pokeball bursts in mid-air -> Act 3: Pikachu lands with electrical sparks..." required>${escapeHtml(
          defaultPrompt
        )}</textarea>
      </div>

      <!-- Drag & Drop Reference Assets -->
      <label>Reference Assets (Drag &amp; Drop or Select File)</label>
      <div class="dropzone-container">
        <!-- Image Dropzone -->
        <div class="dropzone" id="imgDropzone">
          <div class="dropzone-icon">🖼️</div>
          <div class="dropzone-text">Drop Character Reference Image here</div>
          <div class="dropzone-filename" id="imgFilename">${escapeHtml(refImg || 'No image attached')}</div>
          <input type="file" id="imgFileInput" class="file-input" accept="image/*,.png,.jpg,.jpeg,.webp" />
          <input type="hidden" id="referenceImage" value="${escapeHtml(refImg)}" />
        </div>

        <!-- Audio Dropzone -->
        <div class="dropzone" id="audioDropzone">
          <div class="dropzone-icon">🎙️</div>
          <div class="dropzone-text">Drop Reference Voice / Speech Audio here</div>
          <div class="dropzone-filename" id="audioFilename">${escapeHtml(refAud || 'No voice audio attached')}</div>
          <input type="file" id="audioFileInput" class="file-input" accept="audio/*,.wav,.mp3,.ogg,.flac" />
          <input type="hidden" id="referenceAudio" value="${escapeHtml(refAud)}" />
        </div>
      </div>

      <div class="actions">
        <button type="submit" class="btn-submit">⚡ Dispatch Take to Local GPU Runner</button>
      </div>
      <div id="statusBox" class="status-msg"></div>
    </form>
  </div>

  <script>
    const BASE_URL = ${safeJsonForScript(baseUrl)};

    // Pills logic
    function setupPillGroup(containerId, hiddenInputId) {
      const container = document.getElementById(containerId);
      const hiddenInput = document.getElementById(hiddenInputId);
      if (!container || !hiddenInput) return;
      container.querySelectorAll('.pill').forEach(btn => {
        btn.addEventListener('click', () => {
          container.querySelectorAll('.pill').forEach(b => b.classList.remove('active'));
          btn.classList.add('active');
          hiddenInput.value = btn.getAttribute('data-val');
        });
      });
    }
    setupPillGroup('aspectPills', 'aspectRatio');
    setupPillGroup('cameraPills', 'cameraMovement');
    setupPillGroup('durationPills', 'durationSec');

    function clearFirstFrame() {
      const el = document.getElementById('firstFramePath');
      if (el) el.value = '';
      const banner = document.querySelector('.first-frame-banner');
      if (banner) banner.style.display = 'none';
    }

    // Drag and Drop Asset Upload
    function setupDropzone(dropzoneId, fileInputId, hiddenInputId, labelId, prefix) {
      const dropzone = document.getElementById(dropzoneId);
      const fileInput = document.getElementById(fileInputId);
      const hiddenInput = document.getElementById(hiddenInputId);
      const label = document.getElementById(labelId);

      dropzone.addEventListener('click', () => fileInput.click());

      ['dragenter', 'dragover'].forEach(name => {
        dropzone.addEventListener(name, (e) => {
          e.preventDefault();
          dropzone.classList.add('dragover');
        });
      });

      ['dragleave', 'drop'].forEach(name => {
        dropzone.addEventListener(name, (e) => {
          e.preventDefault();
          dropzone.classList.remove('dragover');
        });
      });

      dropzone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) uploadFile(files[0]);
      });

      fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) uploadFile(fileInput.files[0]);
      });

      async function uploadFile(file) {
        label.textContent = 'Uploading ' + file.name + '...';
        const assetId = prefix + '_' + Date.now() + '_' + file.name.replace(/[^a-zA-Z0-9._-]/g, '_');
        try {
          const res = await fetch(BASE_URL + '/runners/local/assets/' + encodeURIComponent(assetId), {
            method: 'PUT',
            body: file
          });
          if (!res.ok) throw new Error('Upload failed with status ' + res.status);
          hiddenInput.value = assetId;
          label.textContent = '✓ ' + assetId;
        } catch (err) {
          label.textContent = '✕ Upload error: ' + err.message;
        }
      }
    }
    setupDropzone('imgDropzone', 'imgFileInput', 'referenceImage', 'imgFilename', 'ref_img');
    setupDropzone('audioDropzone', 'audioFileInput', 'referenceAudio', 'audioFilename', 'ref_audio');

    // Submit Take
    document.getElementById('takeForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const statusBox = document.getElementById('statusBox');
      statusBox.style.display = 'block';
      statusBox.textContent = 'Dispatching take to local runner...';

      const label = document.getElementById('label').value;
      const prompt = document.getElementById('prompt').value;
      const preset = document.getElementById('preset').value;
      const aspect = document.getElementById('aspectRatio').value;
      const camera = document.getElementById('cameraMovement').value;
      const durationSec = parseFloat(document.getElementById('durationSec').value) || 6.0;
      const refImg = document.getElementById('referenceImage').value.trim();
      const refAud = document.getElementById('referenceAudio').value.trim();
      const firstFrame = document.getElementById('firstFramePath').value.trim();

      const payload = {
        model_id: preset,
        weights_format: 'safetensors',
        aspect_ratio: aspect,
        camera_movement: camera,
        duration_sec: durationSec
      };
      if (refImg) payload.reference_image_paths = [refImg];
      if (refAud) payload.reference_audio_path = refAud;
      if (firstFrame) payload.first_frame_path = firstFrame;

      try {
        const res = await fetch(BASE_URL + '/takes', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ label, prompt, action: 'Generate', payload })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Failed to dispatch take');

        const strongId = document.createElement('strong');
        strongId.textContent = String(data.id || '');
        statusBox.replaceChildren(
          document.createTextNode('✓ Take queued successfully: '),
          strongId,
          document.createTextNode('. Ask in chat to monitor progress or preview playback.')
        );
      } catch (err) {
        statusBox.textContent = '✕ Error: ' + err.message;
      }
    });
  </script>
</body>
</html>`;
}

export function renderTakePlayerWidget(opts: WidgetOptions = {}): string {
  const baseUrl = opts.baseUrl || '';
  const take = opts.take;
  const takeId = take ? take.id : '';
  const assetId = take?.image || '';
  const runnerId = opts.runnerId || '';
  const assetUrl = assetId ? `${baseUrl}/assets/${encodeURIComponent(assetId)}` : '';
  const downloadUrl = assetUrl ? `${assetUrl}?download=1` : '';
  const isGenerating = take ? take.status === 'generating' || take.status === 'pending' : false;
  const isTerminalError = take ? take.status === 'failed' || take.status === 'cancelled' : false;
  const formatDurationLabel = (seconds: number): string => {
    const total = Math.max(0, Math.round(seconds));
    if (total < 60) return `${total}s`;
    const mins = Math.floor(total / 60);
    const secs = total % 60;
    if (mins < 60) return `${mins}m ${secs < 10 ? '0' : ''}${secs}s`;
    const hrs = Math.floor(mins / 60);
    const remMins = mins % 60;
    return `${hrs}h ${remMins < 10 ? '0' : ''}${remMins}m`;
  };
  const initialElapsedSec = take ? Math.max(0, take.elapsed_seconds ?? 0) : 0;
  const initialElapsedLabel = `Elapsed ${formatDurationLabel(initialElapsedSec)}`;
  const initialStepLabel =
    take && take.total_steps && take.total_steps > 0
      ? `Step ${take.step ?? 0}/${take.total_steps}`
      : '';
  const initialChunkLabel =
    take && take.total_chunks && take.total_chunks > 0
      ? `Chunk ${take.chunk ?? 0}/${take.total_chunks}`
      : '';
  const initialEtaLabel =
    take && typeof take.eta_seconds === 'number' && Number.isFinite(take.eta_seconds) && take.eta_seconds > 0
      ? `Est. ~${formatDurationLabel(take.eta_seconds)} left`
      : isGenerating
        ? 'Estimating time left...'
        : '';
  const initialDetailParts = [initialStepLabel, initialChunkLabel].filter(Boolean);
  const initialDetailText = isTerminalError
    ? take?.stage || `Generation ${take?.status}`
    : initialDetailParts.length > 0
      ? initialDetailParts.join(' · ')
      : 'Running GPU inference pipeline...';

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RTI — Take Player Widget</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0d14;
      --panel: #131722;
      --panel-2: #191f2e;
      --border: #283046;
      --accent: #6366f1;
      --accent-hover: #818cf8;
      --cyan: #38bdf8;
      --emerald: #10b981;
      --text: #f3f4f6;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .card {
      max-width: 860px;
      margin: 0 auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 24px;
      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.45);
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      margin-bottom: 12px;
    }
    .title {
      font-size: 19px;
      font-weight: 700;
      margin: 0 0 4px 0;
    }
    .status-badge {
      font-size: 11px;
      padding: 4px 10px;
      border-radius: 999px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .status-completed { background: rgba(16, 185, 129, 0.15); color: var(--emerald); border: 1px solid rgba(16, 185, 129, 0.35); }
    .status-generating { background: rgba(56, 189, 248, 0.15); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.35); }
    .status-pending { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .status-failed { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .status-cancelled { background: rgba(148, 163, 184, 0.15); color: var(--muted); border: 1px solid rgba(148, 163, 184, 0.35); }

    /* Progress bar */
    .progress-wrap {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      text-align: center;
      margin: 16px 0;
    }
    .progress-bar-bg {
      height: 8px;
      background: #0d111a;
      border-radius: 999px;
      overflow: hidden;
      margin: 12px 0;
    }
    .progress-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--accent) 0%, var(--cyan) 100%);
      width: ${clampProgressPct(take?.progress)}%;
      transition: width 0.3s ease;
    }

    video, #playerImage {
      width: 100%;
      max-height: 480px;
      background: #000;
      border-radius: 12px;
      margin: 14px 0 8px 0;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
      object-fit: contain;
    }
    #playerAudio {
      width: 100%;
      margin: 14px 0 8px 0;
      border-radius: 8px;
    }
    
    /* Audio visualizer canvas */
    #visualizerCanvas {
      width: 100%;
      height: 52px;
      background: #0a0d14;
      border: 1px solid var(--border);
      border-radius: 8px;
      margin-bottom: 14px;
      display: block;
    }

    .prompt-box {
      font-size: 13px;
      color: var(--muted);
      line-height: 1.5;
      padding: 12px 14px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      margin: 12px 0;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 16px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
    }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--panel-2);
      color: var(--text);
      text-decoration: none;
      padding: 9px 15px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      border: 1px solid var(--border);
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .btn:hover {
      background: #252e42;
      border-color: var(--cyan);
    }
    .btn-primary {
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
    }
    .btn-primary:hover {
      background: var(--accent-hover);
    }
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div>
        <h2 class="title" id="takeLabel">${escapeHtml(take ? take.label : 'Take Preview')}</h2>
        <div style="font-size:12px;color:var(--muted);" id="takeMeta">
          ID: <code style="color:var(--cyan);">${escapeHtml(takeId)}</code>
          ${take?.stage ? ` • Stage: <strong>${escapeHtml(take.stage)}</strong>` : ''}
        </div>
      </div>
      <span id="statusBadge" class="status-badge status-${sanitizeBadgeStatus(take?.status)}">${escapeHtml(take ? take.status : 'pending')}</span>
    </div>

    <!-- Active Generation Progress Banner -->
    <div id="progressContainer" class="progress-wrap" style="display:${isGenerating || (isTerminalError && !assetId) ? 'block' : 'none'};">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;">
        <div style="font-size:14px;font-weight:600;color:${isTerminalError ? '#f87171' : 'var(--cyan)'};" id="progressStage">
          ${isTerminalError ? '✕' : '⚡'} GPU Pipeline: ${escapeHtml(take?.stage || (take?.status ?? 'Pending'))}
        </div>
        <div id="progressPercent" style="font-size:15px;font-weight:700;color:var(--text);font-variant-numeric:tabular-nums;">
          ${clampProgressPct(take?.progress)}%
        </div>
      </div>
      <div class="progress-bar-bg">
        <div id="progressBar" class="progress-bar-fill" style="width:${clampProgressPct(take?.progress)}%;"></div>
      </div>
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;">
        <span id="progressDetail">${escapeHtml(initialDetailText)}</span>
        <span style="display:flex;gap:12px;flex-wrap:wrap;">
          <span id="progressElapsed">⏱ ${escapeHtml(initialElapsedLabel)}</span>
          <span id="progressEta">${initialEtaLabel ? '⏳ ' + escapeHtml(initialEtaLabel) : ''}</span>
        </span>
      </div>
    </div>

    <!-- Universal Media Container (Video / Audio / Image) -->
    <div id="videoContainer" style="display:${assetId ? 'block' : 'none'};">
      <div id="streamBanner" style="display:${assetId ? 'flex' : 'none'};align-items:center;justify-content:space-between;font-size:12px;color:var(--muted);margin-bottom:8px;gap:8px;">
        <span id="streamStatus">Initializing WebRTC stream...</span>
        <span id="streamBytes" style="font-variant-numeric:tabular-nums;"></span>
      </div>
      <video id="playerVideo" controls playsinline autoplay muted loop preload="auto" style="display:none;"></video>
      <audio id="playerAudio" controls preload="auto" style="display:none;"></audio>
      <img id="playerImage" alt="Generated keyframe" style="display:none;" />
      <!-- Synchronized Audio Waveform Canvas -->
      <canvas id="visualizerCanvas" style="display:none;"></canvas>
    </div>

    <div class="prompt-box">
      <strong style="color:var(--text);">Director Prompt:</strong>
      <span id="promptText">${escapeHtml(take ? take.prompt : '')}</span>
    </div>

    <div id="downloadToolbar" class="toolbar" style="display:${assetId ? 'flex' : 'none'};align-items:center;">
      <span id="transportTag" style="font-size:12px;color:var(--muted);">Transport: WebRTC STUN P2P</span>
      <a id="downloadBtn" class="btn btn-primary" href="${escapeHtml(downloadUrl)}" download="${escapeHtml(assetId || 'take.mp4')}" target="_blank" rel="noopener" style="margin-left:auto;">⬇ Download Asset</a>
    </div>
  </div>

  <script>
    const BASE_URL = ${safeJsonForScript(baseUrl)};
    const TAKE_ID = ${safeJsonForScript(takeId)};
    const RUNNER_ID = ${safeJsonForScript(runnerId)};
    let currentStatus = ${safeJsonForScript(take ? take.status : 'pending')};
    let currentAssetId = ${safeJsonForScript(assetId)};
    let takeCreatedAtEpoch = ${safeJsonForScript(take ? take.created_at : Math.floor(Date.now() / 1000))};
    let lastKnownEtaSec = ${safeJsonForScript(take && typeof take.eta_seconds === 'number' ? take.eta_seconds : null)};
    let lastEtaSyncMs = Date.now();
    let lastProgressPct = ${safeJsonForScript(clampProgressPct(take?.progress))};
    let activeBlobUrl = null;
    let loadingAssetId = null;

    window.addEventListener('pagehide', () => {
      if (activeBlobUrl) {
        URL.revokeObjectURL(activeBlobUrl);
        activeBlobUrl = null;
      }
    });

    function mimeForAsset(id) {
      const lower = String(id || '').toLowerCase();
      if (lower.endsWith('.png')) return 'image/png';
      if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
      if (lower.endsWith('.webp')) return 'image/webp';
      if (lower.endsWith('.wav')) return 'audio/wav';
      if (lower.endsWith('.mp3')) return 'audio/mpeg';
      if (lower.endsWith('.ogg')) return 'audio/ogg';
      if (lower.endsWith('.flac')) return 'audio/flac';
      if (lower.endsWith('.webm')) return 'video/webm';
      return 'video/mp4';
    }

    function mediaKindForAsset(id) {
      const lower = String(id || '').toLowerCase();
      if (lower.endsWith('.png') || lower.endsWith('.jpg') || lower.endsWith('.jpeg') || lower.endsWith('.webp')) {
        return 'image';
      }
      if (lower.endsWith('.wav') || lower.endsWith('.mp3') || lower.endsWith('.ogg') || lower.endsWith('.flac')) {
        return 'audio';
      }
      return 'video';
    }

    function formatDuration(seconds) {
      if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) return '0s';
      const total = Math.round(seconds);
      if (total < 60) return total + 's';
      const mins = Math.floor(total / 60);
      const secs = total % 60;
      if (mins < 60) return mins + 'm ' + (secs < 10 ? '0' : '') + secs + 's';
      const hrs = Math.floor(mins / 60);
      const remMins = mins % 60;
      return hrs + 'h ' + (remMins < 10 ? '0' : '') + remMins + 'm';
    }

    function formatEta(seconds) {
      if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds <= 0) return '';
      return 'Est. ~' + formatDuration(seconds) + ' left';
    }

    function formatMb(bytes) {
      return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
    }

    function buildHttpDownloadUrl(id) {
      return BASE_URL + '/assets/' + encodeURIComponent(id) + '?download=1';
    }

    function updateDownloadLink(assetId, blobUrl) {
      const toolbar = document.getElementById('downloadToolbar');
      const btn = document.getElementById('downloadBtn');
      if (toolbar) toolbar.style.display = 'flex';
      if (!btn) return;
      const kind = mediaKindForAsset(assetId);
      btn.textContent = kind === 'audio' ? '⬇ Download Audio' : kind === 'image' ? '⬇ Download Image' : '⬇ Download MP4';
      btn.download = assetId || 'take.mp4';
      btn.href = blobUrl || buildHttpDownloadUrl(assetId);
    }

    async function resolveTargetRunnerId() {
      if (RUNNER_ID) return RUNNER_ID;
      if (!BASE_URL) return '';
      try {
        const res = await fetch(BASE_URL + '/runners');
        if (!res.ok) return '';
        const data = await res.json();
        const list = Array.isArray(data) ? data : (Array.isArray(data && data.runners) ? data.runners : []);
        const online = list.find((r) => r && r.status === 'online') || list[0];
        return online && online.id ? String(online.id) : '';
      } catch {
        return '';
      }
    }

    async function fetchViaWebRtc(assetId, targetPeerId, onProgress) {
      if (!BASE_URL || !targetPeerId || typeof RTCPeerConnection === 'undefined') {
        throw new Error('WebRTC unavailable');
      }

      const ticketRes = await fetch(BASE_URL + '/api/v1/signal/ticket', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}'
      });
      if (!ticketRes.ok) {
        throw new Error('Signal ticket failed: ' + ticketRes.status);
      }
      const ticketJson = await ticketRes.json();
      const wsBase = BASE_URL.replace(/^http:/i, 'ws:').replace(/^https:/i, 'wss:');
      const wsUrl = wsBase + '/api/v1/signal/ws?ticket=' + encodeURIComponent(ticketJson.ticket);

      return await new Promise((resolve, reject) => {
        let settled = false;
        let ws = null;
        let pc = null;
        let dc = null;
        const chunks = [];
        let totalBytes = 0;
        let remoteDescSet = false;
        const pendingIce = [];

        const timeout = setTimeout(() => {
          finishErr(new Error('WebRTC transfer timeout'));
        }, 30000);

        function cleanup() {
          clearTimeout(timeout);
          try { if (dc) dc.close(); } catch {}
          try { if (pc) pc.close(); } catch {}
          try { if (ws && ws.readyState < 2) ws.close(); } catch {}
        }

        function finishOk() {
          if (settled) return;
          settled = true;
          cleanup();
          const outBlob = new Blob(chunks, { type: mimeForAsset(assetId) });
          chunks.length = 0;
          resolve(outBlob);
        }

        function finishErr(err) {
          if (settled) return;
          settled = true;
          cleanup();
          chunks.length = 0;
          reject(err instanceof Error ? err : new Error(String(err)));
        }

        try {
          ws = new WebSocket(wsUrl);
          // STUN only — no TURN relay permitted
          pc = new RTCPeerConnection({
            iceServers: [{ urls: ['stun:stun.cloudflare.com:3478'] }]
          });

          pc.onicecandidate = (ev) => {
            if (ev.candidate && ws && ws.readyState === WebSocket.OPEN) {
              ws.send(JSON.stringify({
                target_peer: targetPeerId,
                type: 'ice',
                payload: ev.candidate.toJSON()
              }));
            }
          };

          pc.onconnectionstatechange = () => {
            if (pc.connectionState === 'failed' || pc.connectionState === 'closed') {
              finishErr(new Error('PeerConnection ' + pc.connectionState));
            }
          };

          dc = pc.createDataChannel('asset_channel', { ordered: true });
          dc.binaryType = 'arraybuffer';

          dc.onopen = () => {
            if (onProgress) onProgress(0, 'Connected via WebRTC DataChannel, requesting MP4...');
            dc.send(JSON.stringify({ action: 'get_asset', id: assetId }));
          };

          dc.onerror = () => {
            finishErr(new Error('WebRTC DataChannel error'));
          };

          dc.onmessage = async (ev) => {
            try {
              if (typeof ev.data === 'string') {
                const msg = JSON.parse(ev.data);
                if (msg.action === 'asset_complete') {
                  finishOk();
                } else if (msg.action === 'error') {
                  finishErr(new Error(msg.message || 'Runner error'));
                }
              } else {
                const buf = ev.data instanceof ArrayBuffer ? ev.data : await ev.data.arrayBuffer();
                chunks.push(buf);
                totalBytes += buf.byteLength;
                if (onProgress) onProgress(totalBytes, 'Streaming via WebRTC DataChannel...');
              }
            } catch (e) {
              finishErr(e);
            }
          };

          ws.onerror = () => finishErr(new Error('Signaling WebSocket error'));
          ws.onclose = () => {
            if (!settled && (!dc || dc.readyState !== 'open')) {
              finishErr(new Error('Signaling closed before DataChannel open'));
            }
          };

          ws.onmessage = async (ev) => {
            try {
              const signal = JSON.parse(String(ev.data));
              if (signal.from_peer && signal.from_peer !== targetPeerId) return;
              if (signal.type === 'answer' && signal.payload) {
                await pc.setRemoteDescription(new RTCSessionDescription(signal.payload));
                remoteDescSet = true;
                while (pendingIce.length > 0) {
                  const cand = pendingIce.shift();
                  await pc.addIceCandidate(new RTCIceCandidate(cand));
                }
              } else if (signal.type === 'ice' && signal.payload) {
                if (!remoteDescSet) {
                  pendingIce.push(signal.payload);
                } else {
                  await pc.addIceCandidate(new RTCIceCandidate(signal.payload));
                }
              }
            } catch (e) {
              finishErr(e);
            }
          };

          ws.onopen = async () => {
            try {
              if (onProgress) onProgress(0, 'Signaling WebRTC offer (STUN only)...');
              const offer = await pc.createOffer();
              await pc.setLocalDescription(offer);
              ws.send(JSON.stringify({
                target_peer: targetPeerId,
                type: 'offer',
                payload: offer
              }));
            } catch (e) {
              finishErr(e);
            }
          };
        } catch (e) {
          finishErr(e);
        }
      });
    }

    async function fetchViaHttpBlob(assetId) {
      const res = await fetch(BASE_URL + '/assets/' + encodeURIComponent(assetId), { mode: 'cors' });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      return await res.blob();
    }

    async function loadAssetStream(assetId) {
      if (!assetId || loadingAssetId === assetId) return;
      loadingAssetId = assetId;
      currentAssetId = assetId;

      const videoContainer = document.getElementById('videoContainer');
      const streamBanner = document.getElementById('streamBanner');
      const streamStatus = document.getElementById('streamStatus');
      const streamBytes = document.getElementById('streamBytes');
      const transportTag = document.getElementById('transportTag');
      const vid = document.getElementById('playerVideo');
      const aud = document.getElementById('playerAudio');
      const img = document.getElementById('playerImage');
      const viz = document.getElementById('visualizerCanvas');
      const kind = mediaKindForAsset(assetId);

      if (videoContainer) videoContainer.style.display = 'block';
      if (streamBanner) streamBanner.style.display = 'flex';
      updateDownloadLink(assetId, null);

      const targetRunnerId = await resolveTargetRunnerId();
      let blob = null;
      let usedTransport = 'WebRTC STUN P2P';

      if (targetRunnerId) {
        try {
          blob = await fetchViaWebRtc(assetId, targetRunnerId, (bytes, label) => {
            if (streamStatus) streamStatus.textContent = label;
            if (streamBytes) streamBytes.textContent = bytes > 0 ? formatMb(bytes) : '';
          });
        } catch (webrtcErr) {
          console.warn('WebRTC stream fallback to HTTP:', webrtcErr);
        }
      }

      if (!blob) {
        usedTransport = 'HTTP Range Stream';
        if (streamStatus) streamStatus.textContent = 'Streaming directly via HTTP Range...';
      }

      let mediaUrl = BASE_URL + '/assets/' + encodeURIComponent(assetId);
      if (blob) {
        if (activeBlobUrl) URL.revokeObjectURL(activeBlobUrl);
        activeBlobUrl = URL.createObjectURL(blob);
        mediaUrl = activeBlobUrl;
        updateDownloadLink(assetId, activeBlobUrl);
        if (streamStatus) streamStatus.textContent = 'Ready (' + usedTransport + ')';
        if (streamBytes) streamBytes.textContent = formatMb(blob.size);
        if (transportTag) transportTag.textContent = 'Transport: ' + usedTransport;
      } else {
        updateDownloadLink(assetId, null);
        if (streamStatus) streamStatus.textContent = 'Direct HTTP Range stream ready';
        if (transportTag) transportTag.textContent = 'Transport: HTTP Range Direct';
      }

      if (vid) vid.style.display = kind === 'video' ? 'block' : 'none';
      if (aud) aud.style.display = kind === 'audio' ? 'block' : 'none';
      if (img) img.style.display = kind === 'image' ? 'block' : 'none';
      if (viz) viz.style.display = kind === 'image' ? 'none' : 'block';

      if (kind === 'image' && img) {
        img.src = mediaUrl;
      } else if (kind === 'audio' && aud) {
        aud.src = mediaUrl;
        initAudioVisualizer(aud);
      } else if (vid) {
        vid.src = mediaUrl;
        vid.play().catch(() => {});
        initAudioVisualizer(vid);
      }
    }

    const downloadBtnEl = document.getElementById('downloadBtn');
    if (downloadBtnEl) {
      downloadBtnEl.addEventListener('click', async (ev) => {
        if (!currentAssetId) return;
        ev.preventDefault();
        try {
          if (activeBlobUrl) {
            const a = document.createElement('a');
            a.href = activeBlobUrl;
            a.download = currentAssetId;
            document.body.appendChild(a);
            a.click();
            a.remove();
            return;
          }
          const blob = await fetchViaHttpBlob(currentAssetId);
          activeBlobUrl = URL.createObjectURL(blob);
          updateDownloadLink(currentAssetId, activeBlobUrl);
          const a = document.createElement('a');
          a.href = activeBlobUrl;
          a.download = currentAssetId;
          document.body.appendChild(a);
          a.click();
          a.remove();
        } catch {
          window.open(buildHttpDownloadUrl(currentAssetId), '_blank', 'noopener');
        }
      });
    }

    if (currentAssetId) {
      loadAssetStream(currentAssetId);
    }

    // Live 1s elapsed/ETA ticker + 2s server polling for generating takes (video, audio, image)
    if (TAKE_ID && (currentStatus === 'generating' || currentStatus === 'pending')) {
      const renderClock = () => {
        if (currentStatus !== 'generating' && currentStatus !== 'pending') return;
        const elapsedEl = document.getElementById('progressElapsed');
        const etaEl = document.getElementById('progressEta');
        const elapsedSec = Math.max(0, Math.floor(Date.now() / 1000) - takeCreatedAtEpoch);
        if (elapsedEl) {
          elapsedEl.textContent = '⏱ Elapsed ' + formatDuration(elapsedSec);
        }
        if (etaEl) {
          let eta = null;
          if (typeof lastKnownEtaSec === 'number' && Number.isFinite(lastKnownEtaSec) && lastKnownEtaSec > 0) {
            const drift = Math.floor((Date.now() - lastEtaSyncMs) / 1000);
            eta = Math.max(1, lastKnownEtaSec - drift);
          } else if (lastProgressPct >= 3 && lastProgressPct < 100 && elapsedSec > 0) {
            eta = Math.max(1, Math.round((elapsedSec * (100 - lastProgressPct)) / lastProgressPct));
          }
          etaEl.textContent = eta ? '⏳ ' + formatEta(eta) : '⏳ Estimating time left...';
        }
      };

      const clockTimer = setInterval(renderClock, 1000);
      renderClock();

      const pollOnce = async () => {
        try {
          const res = await fetch(BASE_URL + '/takes/' + encodeURIComponent(TAKE_ID));
          if (!res.ok) return;
          const data = await res.json();
          const t = (data && data.take) ? data.take : data;
          if (!t || !t.status) return;

          currentStatus = t.status;
          if (typeof t.created_at === 'number' && t.created_at > 0) {
            takeCreatedAtEpoch = t.created_at;
          }
          const pct = typeof t.progress === 'number' && Number.isFinite(t.progress) ? Math.max(0, Math.min(100, t.progress)) : 0;
          lastProgressPct = pct;
          if (typeof t.eta_seconds === 'number' && Number.isFinite(t.eta_seconds)) {
            lastKnownEtaSec = t.eta_seconds;
            lastEtaSyncMs = Date.now();
          }

          const badge = document.getElementById('statusBadge');
          if (badge) {
            const safeStatus = ['pending', 'queued', 'generating', 'completed', 'failed', 'cancelled'].includes(String(t.status))
              ? String(t.status)
              : 'pending';
            badge.className = 'status-badge status-' + safeStatus;
            badge.textContent = safeStatus;
          }
          const bar = document.getElementById('progressBar');
          if (bar) bar.style.width = pct + '%';
          const pctEl = document.getElementById('progressPercent');
          if (pctEl) pctEl.textContent = pct + '%';

          const stageEl = document.getElementById('progressStage');
          const detailEl = document.getElementById('progressDetail');
          const details = [];
          if (t.total_steps && t.total_steps > 0) {
            details.push('Step ' + (t.step ?? 0) + '/' + t.total_steps);
          }
          if (t.total_chunks && t.total_chunks > 0) {
            details.push('Chunk ' + (t.chunk ?? 0) + '/' + t.total_chunks);
          }

          if (t.status === 'failed' || t.status === 'cancelled') {
            clearInterval(pollTimer);
            clearInterval(clockTimer);
            if (stageEl) {
              stageEl.style.color = '#f87171';
              stageEl.textContent = '✕ Generation ' + t.status;
            }
            if (detailEl) detailEl.textContent = t.stage || ('Job ' + t.status);
            const etaEl = document.getElementById('progressEta');
            if (etaEl) etaEl.textContent = '';
            return;
          }

          if (stageEl) {
            stageEl.textContent = '⚡ GPU Pipeline: ' + (t.stage || t.status);
          }
          if (detailEl) {
            detailEl.textContent = details.length > 0 ? details.join(' · ') : 'Running GPU inference pipeline...';
          }
          renderClock();

          if (t.status === 'completed' && t.image) {
            clearInterval(pollTimer);
            clearInterval(clockTimer);
            const prog = document.getElementById('progressContainer');
            if (prog) prog.style.display = 'none';
            await loadAssetStream(t.image);
          }
        } catch (e) {
          console.warn('Poll error:', e);
        }
      };

      const pollTimer = setInterval(pollOnce, 2000);
      pollOnce();
    }

    // Audio Visualizer Canvas (works for both <video> and <audio>)
    function initAudioVisualizer(mediaEl) {
      const target = mediaEl || document.getElementById('playerVideo');
      const canvas = document.getElementById('visualizerCanvas');
      if (!target || !canvas || target.dataset.vizBound === '1') return;
      target.dataset.vizBound = '1';
      const ctx = canvas.getContext('2d');

      let audioCtx = null;
      let analyser = null;
      let dataArray = null;
      let rafId = null;
      let isAnimating = false;

      function stopVisualizer() {
        isAnimating = false;
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      }

      function setup() {
        if (audioCtx) return;
        try {
          audioCtx = new (window.AudioContext || window.webkitAudioContext)();
          const source = audioCtx.createMediaElementSource(target);
          analyser = audioCtx.createAnalyser();
          analyser.fftSize = 64;
          source.connect(analyser);
          analyser.connect(audioCtx.destination);
          dataArray = new Uint8Array(analyser.frequencyBinCount);
        } catch (e) {
          // Cross-origin audio restrictions or user interaction requirement
        }
      }

      function draw() {
        if (!isAnimating) {
          rafId = null;
          return;
        }
        rafId = requestAnimationFrame(draw);
        if (!analyser || !dataArray) return;
        analyser.getByteFrequencyData(dataArray);

        ctx.fillStyle = '#0a0d14';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        const barWidth = (canvas.width / dataArray.length) * 1.5;
        let x = 0;
        for (let i = 0; i < dataArray.length; i++) {
          const barHeight = (dataArray[i] / 255) * canvas.height;
          ctx.fillStyle = 'rgba(56, 189, 248, 0.7)';
          ctx.fillRect(x, canvas.height - barHeight, barWidth - 1, barHeight);
          x += barWidth;
        }
      }

      target.addEventListener('play', () => {
        setup();
        if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume();
        if (!isAnimating) {
          isAnimating = true;
          draw();
        }
      });
      target.addEventListener('pause', stopVisualizer);
      target.addEventListener('ended', stopVisualizer);
      window.addEventListener('pagehide', stopVisualizer);
    }
  </script>
</body>
</html>`;
}

export function renderSequenceStitcherWidget(opts: WidgetOptions = {}): string {
  const baseUrl = opts.baseUrl || '';
  const takes = opts.takes || [];
  const selectedIds = new Set(opts.selectedTakeIds || []);

  const initialTakesJson = safeJsonForScript(
    takes.map((t) => ({
      id: t.id,
      label: t.label,
      prompt: t.prompt,
      status: t.status,
      image: t.image,
      trim_start: 0,
      trim_end: 0,
      selected: selectedIds.size > 0 ? selectedIds.has(t.id) : t.status === 'completed' && Boolean(t.image)
    }))
  );

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RTI — Interactive Sequence Stitcher</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0d13;
      --panel: #131722;
      --panel-2: #191f2e;
      --border: #283046;
      --accent: #6366f1;
      --accent-hover: #818cf8;
      --cyan: #38bdf8;
      --emerald: #10b981;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .container {
      max-width: 1140px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 1.25fr 1fr;
      gap: 22px;
    }
    @media (max-width: 900px) {
      .container { grid-template-columns: 1fr; }
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.4);
    }
    h2 {
      margin: 0 0 6px 0;
      font-size: 19px;
      font-weight: 700;
    }
    .sub {
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 16px;
    }
    .clip-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      max-height: 480px;
      overflow-y: auto;
      padding-right: 4px;
    }
    .clip-item {
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding: 14px;
      border-radius: 12px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      transition: all 0.15s ease;
    }
    .clip-item.selected {
      border-color: var(--accent);
      background: rgba(99, 102, 241, 0.1);
    }
    .clip-main {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .clip-info {
      flex: 1;
      min-width: 0;
    }
    .clip-title {
      font-weight: 700;
      font-size: 14px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .clip-prompt {
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      margin-top: 2px;
    }
    .clip-controls {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    button.icon-btn {
      background: #232a3d;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      cursor: pointer;
      font-size: 12px;
      font-weight: 600;
    }
    button.icon-btn:hover { background: #2e3750; border-color: var(--cyan); }

    /* Per clip trim handles */
    .trim-controls {
      display: flex;
      align-items: center;
      gap: 12px;
      padding-top: 8px;
      border-top: 1px dashed rgba(255, 255, 255, 0.08);
      font-size: 11px;
      color: var(--muted);
    }
    .trim-input-group {
      display: flex;
      align-items: center;
      gap: 4px;
    }
    .trim-input-group input {
      width: 58px;
      padding: 4px 6px;
      background: #0d1018;
      border: 1px solid var(--border);
      border-radius: 6px;
      color: var(--text);
      font-size: 11px;
      text-align: center;
    }

    .controls-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 18px;
    }
    label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    input, select {
      width: 100%;
      padding: 10px 12px;
      background: #0d1018;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      font-size: 13px;
    }
    .primary-btn {
      width: 100%;
      margin-top: 18px;
      background: linear-gradient(135deg, var(--accent) 0%, #4f46e5 100%);
      color: #fff;
      border: none;
      padding: 12px 18px;
      border-radius: 9px;
      font-weight: 700;
      font-size: 14px;
      cursor: pointer;
      box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
      transition: all 0.15s ease;
    }
    .primary-btn:hover {
      background: linear-gradient(135deg, var(--accent-hover) 0%, var(--accent) 100%);
    }
    video {
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #000;
      border-radius: 12px;
      margin-bottom: 12px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }
    .status-banner {
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 8px;
      font-size: 13px;
      background: #0e131f;
      border: 1px solid var(--border);
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="panel">
      <h2>Sequence Stitcher Timeline</h2>
      <div class="sub">Reorder clips, set trim handles, choose transitions, and stitch into a final master MP4.</div>
      <div id="clipList" class="clip-list"></div>

      <div class="controls-row">
        <div>
          <label for="stitchLabel">Master Title</label>
          <input id="stitchLabel" value="Master Episode Sequence" />
        </div>
        <div>
          <label for="transitionMode">Transition Filter</label>
          <select id="transitionMode">
            <option value="cut">Clean Cut (Zero-blend Instant Cut)</option>
            <option value="crossfade">Smooth Crossfade (0.25s xfade)</option>
          </select>
        </div>
      </div>

      <button id="stitchBtn" class="primary-btn">⚡ Render Master Stitched MP4 via FFmpeg</button>
      <div id="statusBanner" class="status-banner">Ready to assemble and render timeline.</div>
    </div>

    <div class="panel">
      <h2>Master Sequence Preview</h2>
      <div class="sub">Inspect individual shot trims or play the stitched master output.</div>
      <video id="previewPlayer" controls playsinline></video>
      <div id="previewCaption" class="sub">Select a clip or render to preview playback.</div>
      <div id="downloadContainer"></div>
    </div>
  </div>

  <script>
    const BASE_URL = ${safeJsonForScript(baseUrl)};
    let clips = ${initialTakesJson};

    const clipListEl = document.getElementById('clipList');
    const previewPlayer = document.getElementById('previewPlayer');
    const previewCaption = document.getElementById('previewCaption');
    const statusBanner = document.getElementById('statusBanner');
    const downloadContainer = document.getElementById('downloadContainer');

    function renderList() {
      if (clips.length === 0) {
        clipListEl.innerHTML = '<div style="padding:28px;text-align:center;color:var(--muted);border:1px dashed var(--border);border-radius:10px;">No takes found. Generate takes via MCP or Take Config widget first.</div>';
        return;
      }
      clipListEl.innerHTML = '';
      clips.forEach((clip, idx) => {
        const row = document.createElement('div');
        row.className = 'clip-item' + (clip.selected ? ' selected' : '');

        const main = document.createElement('div');
        main.className = 'clip-main';

        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.style.width = '18px';
        checkbox.style.height = '18px';
        checkbox.checked = Boolean(clip.selected);
        checkbox.addEventListener('change', () => {
          clip.selected = checkbox.checked;
          renderList();
        });

        const info = document.createElement('div');
        info.className = 'clip-info';
        const titleDiv = document.createElement('div');
        titleDiv.className = 'clip-title';
        titleDiv.textContent = (idx + 1) + '. ' + (clip.label || clip.id);
        const promptDiv = document.createElement('div');
        promptDiv.className = 'clip-prompt';
        promptDiv.textContent = (clip.image ? clip.image : clip.status) + ' — ' + (clip.prompt || '');
        info.replaceChildren(titleDiv, promptDiv);

        const ctrls = document.createElement('div');
        ctrls.className = 'clip-controls';

        const previewBtn = document.createElement('button');
        previewBtn.className = 'icon-btn';
        previewBtn.textContent = 'Preview';
        previewBtn.addEventListener('click', () => {
          if (clip.image) {
            previewPlayer.src = BASE_URL + '/assets/' + encodeURIComponent(clip.image);
            if (clip.trim_start > 0) previewPlayer.currentTime = clip.trim_start;
            previewPlayer.play().catch(() => {});
            previewCaption.textContent = 'Previewing Shot ' + (idx + 1) + ': ' + clip.label;
          }
        });

        const upBtn = document.createElement('button');
        upBtn.className = 'icon-btn';
        upBtn.textContent = '↑';
        upBtn.disabled = idx === 0;
        upBtn.addEventListener('click', () => {
          if (idx > 0) {
            const tmp = clips[idx - 1];
            clips[idx - 1] = clips[idx];
            clips[idx] = tmp;
            renderList();
          }
        });

        const downBtn = document.createElement('button');
        downBtn.className = 'icon-btn';
        downBtn.textContent = '↓';
        downBtn.disabled = idx === clips.length - 1;
        downBtn.addEventListener('click', () => {
          if (idx < clips.length - 1) {
            const tmp = clips[idx + 1];
            clips[idx + 1] = clips[idx];
            clips[idx] = tmp;
            renderList();
          }
        });

        ctrls.appendChild(previewBtn);
        ctrls.appendChild(upBtn);
        ctrls.appendChild(downBtn);

        main.appendChild(checkbox);
        main.appendChild(info);
        main.appendChild(ctrls);
        row.appendChild(main);

        // Trim in/out row
        const trimRow = document.createElement('div');
        trimRow.className = 'trim-controls';

        const inGroup = document.createElement('div');
        inGroup.className = 'trim-input-group';
        const inLabel = document.createElement('span');
        inLabel.textContent = 'Trim In:';
        const trimInInput = document.createElement('input');
        trimInInput.type = 'number';
        trimInInput.min = '0';
        trimInInput.step = '0.1';
        trimInInput.value = String(clip.trim_start || 0);
        trimInInput.className = 'trim-in-input';
        inGroup.append(inLabel, trimInInput, document.createTextNode('s'));

        const outGroup = document.createElement('div');
        outGroup.className = 'trim-input-group';
        const outLabel = document.createElement('span');
        outLabel.textContent = 'Trim Out:';
        const trimOutInput = document.createElement('input');
        trimOutInput.type = 'number';
        trimOutInput.min = '0';
        trimOutInput.step = '0.1';
        trimOutInput.value = String(clip.trim_end || 0);
        trimOutInput.className = 'trim-out-input';
        outGroup.append(outLabel, trimOutInput, document.createTextNode('s'));

        trimRow.append(inGroup, outGroup);
        trimInInput.addEventListener('change', () => {
          clip.trim_start = parseFloat(trimInInput.value) || 0;
        });
        trimOutInput.addEventListener('change', () => {
          clip.trim_end = parseFloat(trimOutInput.value) || 0;
        });

        row.appendChild(trimRow);
        clipListEl.appendChild(row);
      });
    }

    document.getElementById('stitchBtn').addEventListener('click', async () => {
      const selectedClips = clips.filter((c) => c.selected);
      if (selectedClips.length === 0) {
        statusBanner.textContent = 'Please select at least 1 completed take to stitch.';
        return;
      }
      const label = document.getElementById('stitchLabel').value || 'Master Episode Sequence';
      const transition = document.getElementById('transitionMode').value;
      statusBanner.textContent = 'Rendering master sequence with FFmpeg ' + transition + '...';

      try {
        const payloadClips = selectedClips.map(c => ({
          take_id: c.id,
          trim_start: c.trim_start || undefined,
          trim_end: c.trim_end && c.trim_end > (c.trim_start || 0) ? c.trim_end : undefined
        }));

        const res = await fetch(BASE_URL + '/takes/stitch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            clips: payloadClips,
            take_ids: selectedClips.map(c => c.id),
            label,
            transition,
            crossfade_duration_sec: transition === 'crossfade' ? 0.25 : 0
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Stitching failed');

        const assetUrl = BASE_URL + '/assets/' + encodeURIComponent(data.take.image);
        previewPlayer.src = assetUrl;
        previewPlayer.play().catch(() => {});
        previewCaption.textContent = 'Playing Master: ' + data.take.label;
        const strongMaster = document.createElement('strong');
        strongMaster.textContent = String(data.take.image || '');
        statusBanner.replaceChildren(document.createTextNode('✓ Master created: '), strongMaster);
        const dlAnchor = document.createElement('a');
        dlAnchor.href = assetUrl;
        dlAnchor.download = String(data.take.image || 'master.mp4');
        dlAnchor.style.cssText = 'display:inline-block;margin-top:12px;background:var(--emerald);color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:700;font-size:13px;';
        dlAnchor.textContent = '⬇ Download Master MP4';
        downloadContainer.replaceChildren(dlAnchor);
      } catch (err) {
        statusBanner.textContent = '✕ Error: ' + err.message;
      }
    });

    renderList();
  </script>
</body>
</html>`;
}

export function renderTimelineWidget(opts: WidgetOptions = {}): string {
  const baseUrl = opts.baseUrl || '';
  const title = opts.timelineTitle || 'Timeline';
  const transition = opts.timelineTransition === 'crossfade' ? 'crossfade' : 'cut';
  const crossfadeSec =
    typeof opts.timelineCrossfadeSec === 'number' && Number.isFinite(opts.timelineCrossfadeSec)
      ? opts.timelineCrossfadeSec
      : 0.25;
  const shots = opts.timelineShots || [];
  const totalDur = shots.reduce((acc, s) => Math.max(acc, s.end_sec || 0), 0);

  const initialShotsJson = safeJsonForScript(
    shots.map((s) => ({
      ...s,
      included: s.status === 'completed' && Boolean(s.image),
      trim_start: s.trim_start ?? 0,
      trim_end: s.trim_end ?? 0
    }))
  );

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RTI — ${escapeHtml(title)}</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0d14;
      --panel: #131722;
      --panel-2: #191f2e;
      --border: #283046;
      --accent: #6366f1;
      --accent-hover: #818cf8;
      --cyan: #38bdf8;
      --emerald: #10b981;
      --amber: #f59e0b;
      --text: #f3f4f6;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 16px;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .shell {
      max-width: 1080px;
      margin: 0 auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
    }
    .top-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 14px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    .title-group h2 {
      margin: 0;
      font-size: 17px;
      font-weight: 700;
    }
    .title-sub {
      margin-top: 3px;
      font-size: 12px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    .btn-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    button, a.btn-link {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      border: 1px solid var(--border);
      background: #232a3d;
      color: var(--text);
      transition: all 0.15s ease;
    }
    button:hover, a.btn-link:hover { border-color: var(--cyan); background: #2c354d; }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-play {
      background: linear-gradient(135deg, #0284c7, #2563eb);
      border-color: rgba(56, 189, 248, 0.45);
      color: #fff;
    }
    .btn-stitch {
      background: linear-gradient(135deg, var(--accent), #4f46e5);
      border-color: rgba(129, 140, 248, 0.5);
      color: #fff;
    }
    .btn-emerald {
      background: linear-gradient(135deg, #059669, var(--emerald));
      border-color: rgba(16, 185, 129, 0.5);
      color: #fff;
    }
    .player-stage {
      background: #06080e;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      margin-bottom: 14px;
    }
    .player-stage video {
      width: 100%;
      max-height: 360px;
      display: block;
      background: #000;
    }
    .player-caption {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 12px;
      font-size: 12px;
      color: var(--muted);
      border-top: 1px solid var(--border);
      font-variant-numeric: tabular-nums;
    }
    .track-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 8px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }
    .timeline-track {
      display: flex;
      gap: 10px;
      overflow-x: auto;
      padding: 10px;
      background: #0b0e17;
      border: 1px solid var(--border);
      border-radius: 12px;
      min-height: 184px;
    }
    .shot-card {
      flex: 0 0 230px;
      display: flex;
      flex-direction: column;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }
    .shot-card.active {
      border-color: var(--cyan);
      box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
    }
    .shot-card.excluded { opacity: 0.55; }
    .shot-thumb {
      position: relative;
      height: 100px;
      background: #070a12;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      overflow: hidden;
    }
    .shot-thumb img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .shot-badge {
      position: absolute;
      top: 6px;
      left: 6px;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 10px;
      font-weight: 700;
      background: rgba(11, 13, 20, 0.85);
      color: #fff;
      border: 1px solid rgba(255, 255, 255, 0.16);
    }
    .shot-dur {
      position: absolute;
      bottom: 6px;
      right: 6px;
      padding: 2px 7px;
      border-radius: 6px;
      font-size: 10px;
      font-weight: 700;
      background: rgba(11, 13, 20, 0.85);
      color: var(--cyan);
      font-variant-numeric: tabular-nums;
    }
    .shot-body {
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      flex: 1;
    }
    .shot-title {
      font-size: 12px;
      font-weight: 700;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .shot-tc {
      font-size: 11px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    .mini-bar-bg {
      width: 100%;
      height: 6px;
      border-radius: 999px;
      background: #232a3d;
      overflow: hidden;
    }
    .mini-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--accent), var(--cyan));
      transition: width 0.3s ease;
    }
    .shot-actions {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 4px;
      padding-top: 4px;
      border-top: 1px dashed rgba(255, 255, 255, 0.08);
    }
    .shot-actions button {
      padding: 3px 7px;
      font-size: 11px;
    }
    .trim-row {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 10px;
      color: var(--muted);
    }
    .trim-row input {
      width: 48px;
      padding: 2px 4px;
      background: #0d1018;
      border: 1px solid var(--border);
      border-radius: 5px;
      color: var(--text);
      font-size: 10px;
      text-align: center;
    }
    .section-box {
      margin-top: 12px;
      padding: 12px;
      border-radius: 10px;
      background: #0e131f;
      border: 1px solid var(--border);
    }
    .continue-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .continue-row input[type="text"], .stitch-row input[type="text"], select {
      background: #0a0d16;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      padding: 7px 10px;
      font-size: 12px;
    }
    .continue-row input[type="text"] { flex: 1; min-width: 220px; }
    .stitch-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      justify-content: space-between;
    }
    .status-line {
      margin-top: 8px;
      font-size: 12px;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="top-bar">
      <div class="title-group">
        <h2 id="timelineTitle">${escapeHtml(title)}</h2>
        <div id="timelineSummary" class="title-sub">
          ${shots.length} shot${shots.length === 1 ? '' : 's'} · Total ${totalDur.toFixed(1)}s · Transition: ${escapeHtml(transition)}
        </div>
      </div>
      <div class="btn-row">
        <button type="button" id="playAllBtn" class="btn-play">▶ Play Timeline</button>
        <button type="button" id="stopSeqBtn">■ Stop</button>
      </div>
    </div>

    <div class="player-stage">
      <video id="timelineVideo" controls playsinline></video>
      <div class="player-caption">
        <span id="activeShotCaption">Click any shot below or press ▶ Play Timeline.</span>
        <span id="activeTimecode">00:00.0 / ${totalDur.toFixed(1)}s</span>
      </div>
    </div>

    <div class="track-header">
      <span>Shot Track (Ordered)</span>
      <span id="trackHint">Reorder, trim, continue, or optionally stitch into a master MP4</span>
    </div>
    <div id="timelineTrack" class="timeline-track"></div>

    <!-- Optional Continue Scene from Final Completed Shot -->
    <div class="section-box">
      <div class="continue-row">
        <strong style="font-size:12px;color:var(--emerald);white-space:nowrap;">+ Continue Scene:</strong>
        <input type="text" id="continuePrompt" placeholder="Describe what happens next from the final frame of the last shot..." />
        <select id="continueDuration">
          <option value="5">5s (pi-H3 2-Step)</option>
          <option value="10" selected>10s (pi-H3 2-Step)</option>
        </select>
        <button type="button" id="continueBtn" class="btn-emerald">+ Append Next Shot</button>
      </div>
      <div id="continueStatus" class="status-line" style="display:none;"></div>
    </div>

    <!-- Optional Stitch via Existing /takes/stitch -->
    <div class="section-box">
      <div class="stitch-row">
        <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;flex:1;">
          <strong style="font-size:12px;color:var(--text);">Optional Stitch:</strong>
          <input type="text" id="stitchLabel" value="${escapeHtml(title)} (Master Cut)" style="min-width:200px;" />
          <select id="stitchTransition">
            <option value="cut" ${transition === 'cut' ? 'selected' : ''}>Clean Cut</option>
            <option value="crossfade" ${transition === 'crossfade' ? 'selected' : ''}>Crossfade (${crossfadeSec}s)</option>
          </select>
        </div>
        <div class="btn-row">
          <button type="button" id="stitchBtn" class="btn-stitch">⚡ Stitch Master MP4</button>
          <a id="masterDownloadLink" class="btn-link btn-emerald" href="#" download style="display:none;">⬇ Download Master</a>
        </div>
      </div>
      <div id="stitchStatus" class="status-line">Ready — preview shots above or click Stitch Master MP4 when happy with the timeline.</div>
    </div>
  </div>

  <script>
    (function () {
      const BASE_URL = ${safeJsonForScript(baseUrl)};
      const CROSSFADE_SEC = ${safeJsonForScript(crossfadeSec)};
      let shots = ${initialShotsJson};
      let activeIndex = -1;
      let playingSequence = false;

      const videoEl = document.getElementById('timelineVideo');
      const trackEl = document.getElementById('timelineTrack');
      const summaryEl = document.getElementById('timelineSummary');
      const activeCaptionEl = document.getElementById('activeShotCaption');
      const activeTimecodeEl = document.getElementById('activeTimecode');
      const stitchStatusEl = document.getElementById('stitchStatus');
      const continueStatusEl = document.getElementById('continueStatus');
      const masterDownloadLink = document.getElementById('masterDownloadLink');

      function fmtTime(sec) {
        if (typeof sec !== 'number' || !Number.isFinite(sec) || sec < 0) return '00:00.0';
        const m = Math.floor(sec / 60);
        const s = (sec % 60).toFixed(1).padStart(4, '0');
        return String(m).padStart(2, '0') + ':' + s;
      }

      function fmtShort(sec) {
        if (typeof sec !== 'number' || !Number.isFinite(sec) || sec < 0) return '0s';
        const t = Math.round(sec);
        if (t < 60) return t + 's';
        const m = Math.floor(t / 60);
        const s = t % 60;
        return m + 'm ' + (s < 10 ? '0' : '') + s + 's';
      }

      function recomputeTimecodes() {
        const trans = document.getElementById('stitchTransition').value;
        let cursor = 0;
        shots.forEach((s, i) => {
          s.index = i;
          const rawDur = typeof s.duration_sec === 'number' && s.duration_sec > 0 ? s.duration_sec : 0;
          const tIn = Math.max(0, Number(s.trim_start) || 0);
          const tOut = Number(s.trim_end) || 0;
          const effDur = rawDur > 0
            ? Math.max(0.1, (tOut > tIn && tOut <= rawDur ? tOut : rawDur) - tIn)
            : 0;
          s.start_sec = cursor;
          s.end_sec = cursor + effDur;
          if (effDur > 0) {
            cursor += effDur;
            if (trans === 'crossfade' && i < shots.length - 1 && effDur > CROSSFADE_SEC) {
              cursor = Math.max(0, cursor - CROSSFADE_SEC);
            }
          }
        });
        summaryEl.textContent =
          shots.length + ' shot' + (shots.length === 1 ? '' : 's') +
          ' · Total ' + fmtTime(cursor) +
          ' · Transition: ' + trans;
        return cursor;
      }

      async function resolvePlayableSrc(assetName) {
        if (!assetName) return '';
        return BASE_URL + '/assets/' + encodeURIComponent(assetName);
      }

      async function playShot(idx, continueSeq) {
        if (idx < 0 || idx >= shots.length) {
          playingSequence = false;
          return;
        }
        const s = shots[idx];
        activeIndex = idx;
        playingSequence = Boolean(continueSeq);
        renderTrack();
        const totalDur = recomputeTimecodes();
        activeTimecodeEl.textContent = fmtTime(s.start_sec) + ' / ' + fmtTime(totalDur);

        if (!s.image || s.status !== 'completed') {
          activeCaptionEl.textContent =
            'Shot ' + (idx + 1) + ': ' + s.label + ' (' + s.status + ' · ' + (s.progress || 0) + '%)';
          if (playingSequence) {
            playNextCompleted(idx + 1);
          }
          return;
        }

        activeCaptionEl.textContent = 'Loading Shot ' + (idx + 1) + '/' + shots.length + ': ' + s.label + '...';
        const src = await resolvePlayableSrc(s.image);
        videoEl.src = src;
        videoEl.onloadedmetadata = () => {
          const tIn = Math.max(0, Number(s.trim_start) || 0);
          if (tIn > 0 && tIn < videoEl.duration) videoEl.currentTime = tIn;
          videoEl.play().catch(() => {});
        };
        activeCaptionEl.textContent =
          'Shot ' + (idx + 1) + '/' + shots.length + ': ' + s.label + ' (' + fmtTime(s.start_sec) + ' – ' + fmtTime(s.end_sec) + ')';
      }

      function playNextCompleted(fromIdx) {
        for (let i = fromIdx; i < shots.length; i++) {
          if (shots[i].included && shots[i].status === 'completed' && shots[i].image) {
            playShot(i, true);
            return;
          }
        }
        playingSequence = false;
        activeCaptionEl.textContent = '✓ Timeline playback finished.';
      }

      videoEl.addEventListener('timeupdate', () => {
        if (activeIndex < 0 || activeIndex >= shots.length) return;
        const s = shots[activeIndex];
        const tOut = Number(s.trim_end) || 0;
        const tIn = Math.max(0, Number(s.trim_start) || 0);
        if (tOut > tIn && videoEl.currentTime >= tOut) {
          if (playingSequence) {
            playNextCompleted(activeIndex + 1);
          } else {
            videoEl.pause();
          }
        }
      });

      videoEl.addEventListener('ended', () => {
        if (playingSequence) {
          playNextCompleted(activeIndex + 1);
        }
      });

      function renderTrack() {
        recomputeTimecodes();
        trackEl.innerHTML = '';
        if (shots.length === 0) {
          trackEl.innerHTML = '<div style="margin:auto;color:var(--muted);font-size:13px;">No takes in this timeline yet.</div>';
          return;
        }
        shots.forEach((s, idx) => {
          const card = document.createElement('div');
          card.className = 'shot-card' + (idx === activeIndex ? ' active' : '') + (!s.included ? ' excluded' : '');

          const thumb = document.createElement('div');
          thumb.className = 'shot-thumb';
          thumb.onclick = () => playShot(idx, false);
          if (s.thumbnail_url) {
            const img = document.createElement('img');
            img.src = s.thumbnail_url;
            img.alt = s.label || ('Shot ' + (idx + 1));
            thumb.appendChild(img);
          } else {
            const ph = document.createElement('div');
            ph.style.cssText = 'font-size:12px;color:var(--muted);text-align:center;padding:8px;';
            ph.textContent = s.status === 'completed' ? '▶ Click to Preview' : ('⚡ ' + (s.stage || s.status));
            thumb.appendChild(ph);
          }

          const numBadge = document.createElement('span');
          numBadge.className = 'shot-badge';
          numBadge.textContent = '#' + (idx + 1);
          thumb.appendChild(numBadge);

          const durBadge = document.createElement('span');
          durBadge.className = 'shot-dur';
          durBadge.textContent = s.duration_sec ? s.duration_sec.toFixed(1) + 's' : ((s.progress || 0) + '%');
          thumb.appendChild(durBadge);

          const body = document.createElement('div');
          body.className = 'shot-body';

          const titleEl = document.createElement('div');
          titleEl.className = 'shot-title';
          titleEl.title = s.label || s.take_id;
          titleEl.textContent = s.label || s.take_id;
          body.appendChild(titleEl);

          const tcEl = document.createElement('div');
          tcEl.className = 'shot-tc';
          if (s.status === 'generating' || s.status === 'pending') {
            const etaPart = s.eta_seconds ? (' · ~' + fmtShort(s.eta_seconds) + ' left') : '';
            tcEl.textContent = (s.stage || s.status) + ' · ' + (s.progress || 0) + '%' + etaPart;
          } else {
            tcEl.textContent = fmtTime(s.start_sec) + ' → ' + fmtTime(s.end_sec);
          }
          body.appendChild(tcEl);

          if (s.status === 'generating' || s.status === 'pending') {
            const barBg = document.createElement('div');
            barBg.className = 'mini-bar-bg';
            const barFill = document.createElement('div');
            barFill.className = 'mini-bar-fill';
            barFill.style.width = Math.max(0, Math.min(100, s.progress || 0)) + '%';
            barBg.appendChild(barFill);
            body.appendChild(barBg);
          }

          const trimRow = document.createElement('div');
          trimRow.className = 'trim-row';
          const inSpan = document.createElement('span');
          inSpan.textContent = 'In';
          const inEl = document.createElement('input');
          inEl.type = 'number';
          inEl.min = '0';
          inEl.step = '0.1';
          inEl.value = String(s.trim_start || 0);
          inEl.className = 't-in';
          const outSpan = document.createElement('span');
          outSpan.textContent = 'Out';
          const outEl = document.createElement('input');
          outEl.type = 'number';
          outEl.min = '0';
          outEl.step = '0.1';
          outEl.value = String(s.trim_end || 0);
          outEl.className = 't-out';
          trimRow.append(inSpan, inEl, outSpan, outEl);
          inEl.onchange = () => { s.trim_start = parseFloat(inEl.value) || 0; recomputeTimecodes(); };
          outEl.onchange = () => { s.trim_end = parseFloat(outEl.value) || 0; recomputeTimecodes(); };
          body.appendChild(trimRow);

          const actions = document.createElement('div');
          actions.className = 'shot-actions';

          const incBox = document.createElement('input');
          incBox.type = 'checkbox';
          incBox.checked = Boolean(s.included);
          incBox.title = 'Include in playback & stitch';
          incBox.onchange = () => { s.included = incBox.checked; renderTrack(); };

          const leftBtn = document.createElement('button');
          leftBtn.type = 'button';
          leftBtn.textContent = '←';
          leftBtn.disabled = idx === 0;
          leftBtn.onclick = () => {
            if (idx > 0) {
              const tmp = shots[idx - 1];
              shots[idx - 1] = shots[idx];
              shots[idx] = tmp;
              renderTrack();
            }
          };

          const rightBtn = document.createElement('button');
          rightBtn.type = 'button';
          rightBtn.textContent = '→';
          rightBtn.disabled = idx === shots.length - 1;
          rightBtn.onclick = () => {
            if (idx < shots.length - 1) {
              const tmp = shots[idx + 1];
              shots[idx + 1] = shots[idx];
              shots[idx] = tmp;
              renderTrack();
            }
          };

          const playBtn = document.createElement('button');
          playBtn.type = 'button';
          playBtn.textContent = '▶';
          playBtn.disabled = !(s.status === 'completed' && s.image);
          playBtn.onclick = () => playShot(idx, false);

          actions.appendChild(incBox);
          actions.appendChild(leftBtn);
          actions.appendChild(rightBtn);
          actions.appendChild(playBtn);
          body.appendChild(actions);

          card.appendChild(thumb);
          card.appendChild(body);
          trackEl.appendChild(card);
        });
      }

      document.getElementById('playAllBtn').addEventListener('click', () => {
        playNextCompleted(0);
      });
      document.getElementById('stopSeqBtn').addEventListener('click', () => {
        playingSequence = false;
        videoEl.pause();
      });
      document.getElementById('stitchTransition').addEventListener('change', () => {
        recomputeTimecodes();
      });

      document.getElementById('continueBtn').addEventListener('click', async () => {
        const prompt = document.getElementById('continuePrompt').value.trim();
        if (!prompt) {
          continueStatusEl.style.display = 'block';
          continueStatusEl.textContent = 'Enter a prompt describing what happens next.';
          return;
        }
        const lastCompleted = [...shots].reverse().find((s) => s.status === 'completed' && s.image);
        if (!lastCompleted) {
          continueStatusEl.style.display = 'block';
          continueStatusEl.textContent = 'No completed shot found on the timeline to continue from.';
          return;
        }
        const btn = document.getElementById('continueBtn');
        btn.disabled = true;
        continueStatusEl.style.display = 'block';
        continueStatusEl.textContent = 'Extracting final frame & audio tail from "' + lastCompleted.label + '"...';
        try {
          const contRes = await fetch(BASE_URL + '/takes/' + encodeURIComponent(lastCompleted.take_id) + '/continuation', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ tail_audio_sec: 0.25 })
          });
          const contData = await contRes.json();
          if (!contRes.ok) throw new Error(contData.error || 'Failed to extract continuation state');

          const durSec = Number(document.getElementById('continueDuration').value) || 10;
          const nextNum = shots.length + 1;
          const genRes = await fetch(BASE_URL + '/takes', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              label: 'Shot ' + nextNum + ' (Continuation)',
              prompt,
              action: 'Generate',
              payload: {
                model_id: 'minimax-h3-pi-2step-dwd-int8.safetensors',
                weights_format: 'safetensors',
                duration_sec: durSec,
                steps: 2,
                continuation: true,
                first_frame_path: contData.frame_asset_id,
                reference_audio_tail: contData.audio_tail_asset_id || undefined
              }
            })
          });
          const genData = await genRes.json();
          if (!genRes.ok) throw new Error(genData.error || 'Failed to queue continuation take');

          shots.push({
            index: shots.length,
            take_id: genData.id,
            label: genData.label || ('Shot ' + nextNum),
            prompt,
            status: genData.status || 'pending',
            image: null,
            asset_url: null,
            thumbnail_url: contData.frame_url || null,
            duration_sec: null,
            start_sec: 0,
            end_sec: 0,
            width: null,
            height: null,
            has_audio: true,
            progress: 0,
            step: 0,
            total_steps: 2,
            stage: 'Queued',
            elapsed_seconds: 0,
            eta_seconds: null,
            created_at: Math.floor(Date.now() / 1000),
            included: true,
            trim_start: 0,
            trim_end: 0
          });
          document.getElementById('continuePrompt').value = '';
          continueStatusEl.textContent = '✓ Queued continuation Shot ' + nextNum + ' (' + genData.id + '). Tracking live progress...';
          renderTrack();
        } catch (err) {
          continueStatusEl.textContent = '✕ ' + err.message;
        } finally {
          btn.disabled = false;
        }
      });

      document.getElementById('stitchBtn').addEventListener('click', async () => {
        const chosen = shots.filter((s) => s.included && s.status === 'completed' && s.image);
        if (chosen.length === 0) {
          stitchStatusEl.textContent = 'Include at least 1 completed shot to stitch.';
          return;
        }
        const label = document.getElementById('stitchLabel').value.trim() || 'Stitched Master Cut';
        const transition = document.getElementById('stitchTransition').value;
        stitchStatusEl.textContent = 'Stitching ' + chosen.length + ' shot(s) via FFmpeg (' + transition + ')...';
        try {
          const clips = chosen.map((s) => ({
            take_id: s.take_id,
            trim_start: s.trim_start > 0 ? s.trim_start : undefined,
            trim_end: s.trim_end > (s.trim_start || 0) ? s.trim_end : undefined
          }));
          const res = await fetch(BASE_URL + '/takes/stitch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              take_ids: chosen.map((s) => s.take_id),
              clips,
              label,
              transition,
              crossfade_duration_sec: transition === 'crossfade' ? CROSSFADE_SEC : 0
            })
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Stitching failed');

          const assetName = data.take.image;
          const dlUrl = BASE_URL + '/assets/' + encodeURIComponent(assetName) + '?download=1';
          masterDownloadLink.href = dlUrl;
          masterDownloadLink.download = assetName;
          masterDownloadLink.style.display = 'inline-flex';
          const strongAsset = document.createElement('strong');
          strongAsset.textContent = String(assetName || '');
          stitchStatusEl.replaceChildren(document.createTextNode('✓ Stitched master ready: '), strongAsset);
          playingSequence = false;
          const src = await resolvePlayableSrc(assetName);
          videoEl.src = src;
          videoEl.play().catch(() => {});
          activeCaptionEl.textContent = 'Playing Stitched Master: ' + data.take.label;
        } catch (err) {
          stitchStatusEl.textContent = '✕ Stitch error: ' + err.message;
        }
      });

      // Live poll any generating/pending shots on the timeline every 2.5s
      setInterval(async () => {
        const activeShots = shots.filter((s) => s.status === 'generating' || s.status === 'pending');
        if (activeShots.length === 0) return;
        let changed = false;
        for (const s of activeShots) {
          try {
            const res = await fetch(BASE_URL + '/takes/' + encodeURIComponent(s.take_id));
            if (!res.ok) continue;
            const t = await res.json();
            if (!t || !t.status) continue;
            s.status = t.status;
            s.progress = typeof t.progress === 'number' ? t.progress : s.progress;
            s.stage = t.stage || s.stage;
            s.step = t.step;
            s.total_steps = t.total_steps;
            s.elapsed_seconds = t.elapsed_seconds || 0;
            s.eta_seconds = t.eta_seconds;
            if (t.status === 'completed' && t.image) {
              s.image = t.image;
              s.asset_url = BASE_URL + '/assets/' + encodeURIComponent(t.image);
              s.included = true;
            }
            changed = true;
          } catch (_e) {}
        }
        if (changed) renderTrack();
      }, 2500);

      renderTrack();
    })();
  </script>
</body>
</html>`;
}
