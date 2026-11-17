import { TakeRecord } from './db.js';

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
}

function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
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
            <option value="minimax-h3-fl2va-int8.safetensors" ${
              defaultModelId.includes('fl2va') || defaultModelId === 'minimax-h3' ? 'selected' : ''
            }>MiniMax H3 Video+Audio (T2VA / FL2VA INT8 ConvRot .safetensors)</option>
            <option value="minimax-h3-ref2va-int8.safetensors" ${
              defaultModelId.includes('ref2va') ? 'selected' : ''
            }>MiniMax H3 Ref2VA Multi-Reference (.safetensors)</option>
            <option value="minimax-h3-fastvideo-8step.safetensors">FastVideo FastH3 8-Step Distilled (.safetensors)</option>
            <option value="wan-2.1-t2v-14b-fp8.safetensors">Wan 2.1 14B Cinema (.safetensors)</option>
            <option value="ming-3.0-tts-0.5b.safetensors">Ming 3.0 TTS Voice Synth (.safetensors)</option>
            <option value="sdxl-base-1.0.safetensors">SDXL 1.0 Keyframe Generator (.safetensors)</option>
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
    const BASE_URL = ${JSON.stringify(baseUrl)};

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

        statusBox.innerHTML = '✓ Take queued successfully: <strong>' + data.id + '</strong>. Ask in chat to monitor progress or preview playback.';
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
      width: ${take ? take.progress : 0}%;
      transition: width 0.3s ease;
    }

    video {
      width: 100%;
      max-height: 480px;
      background: #000;
      border-radius: 12px;
      margin: 14px 0 8px 0;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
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
      <span id="statusBadge" class="status-badge status-${take ? take.status : 'pending'}">${escapeHtml(take ? take.status : 'pending')}</span>
    </div>

    <!-- Active Generation Progress Banner -->
    <div id="progressContainer" class="progress-wrap" style="display:${isGenerating ? 'block' : 'none'};">
      <div style="font-size:14px;font-weight:600;color:var(--cyan);" id="progressStage">
        ⚡ GPU Pipeline Active: ${escapeHtml(take?.stage || 'Synthesizing')} (${take ? take.progress : 0}%)
      </div>
      <div class="progress-bar-bg">
        <div id="progressBar" class="progress-bar-fill" style="width:${take ? take.progress : 0}%;"></div>
      </div>
      <div style="font-size:12px;color:var(--muted);" id="progressDetail">
        Executing CUDA DiT flow-matching and neural video/audio decoding...
      </div>
    </div>

    <!-- Video Element -->
    <div id="videoContainer" style="display:${assetId ? 'block' : 'none'};">
      <div id="streamBanner" style="display:${assetId ? 'flex' : 'none'};align-items:center;justify-content:space-between;font-size:12px;color:var(--muted);margin-bottom:8px;gap:8px;">
        <span id="streamStatus">Initializing WebRTC stream...</span>
        <span id="streamBytes" style="font-variant-numeric:tabular-nums;"></span>
      </div>
      <video id="playerVideo" controls playsinline autoplay muted loop preload="auto"></video>
      <!-- Synchronized Audio Waveform Canvas -->
      <canvas id="visualizerCanvas"></canvas>
    </div>

    <div class="prompt-box">
      <strong style="color:var(--text);">Director Prompt:</strong>
      <span id="promptText">${escapeHtml(take ? take.prompt : '')}</span>
    </div>

    <div id="downloadToolbar" class="toolbar" style="display:${assetId ? 'flex' : 'none'};align-items:center;">
      <span id="transportTag" style="font-size:12px;color:var(--muted);">Transport: WebRTC STUN P2P</span>
      <a id="downloadBtn" class="btn btn-primary" href="${escapeHtml(downloadUrl)}" download="${escapeHtml(assetId || 'take.mp4')}" style="margin-left:auto;">⬇ Download MP4</a>
    </div>
  </div>

  <script>
    const BASE_URL = ${JSON.stringify(baseUrl)};
    const TAKE_ID = ${JSON.stringify(takeId)};
    const RUNNER_ID = ${JSON.stringify(runnerId)};
    let currentStatus = ${JSON.stringify(take ? take.status : 'pending')};
    let currentAssetId = ${JSON.stringify(assetId)};
    let activeBlobUrl = null;
    let loadingAssetId = null;

    function mimeForAsset(id) {
      const lower = String(id || '').toLowerCase();
      if (lower.endsWith('.png')) return 'image/png';
      if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
      if (lower.endsWith('.webp')) return 'image/webp';
      if (lower.endsWith('.wav')) return 'audio/wav';
      return 'video/mp4';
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
        const list = Array.isArray(data.runners) ? data.runners : [];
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
          resolve(new Blob(chunks, { type: mimeForAsset(assetId) }));
        }

        function finishErr(err) {
          if (settled) return;
          settled = true;
          cleanup();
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
        usedTransport = 'HTTP Fallback';
        if (streamStatus) streamStatus.textContent = 'Streaming via HTTP fallback...';
        try {
          blob = await fetchViaHttpBlob(assetId);
        } catch (httpErr) {
          console.warn('HTTP Blob fallback failed, using direct URL:', httpErr);
        }
      }

      if (blob) {
        if (activeBlobUrl) URL.revokeObjectURL(activeBlobUrl);
        activeBlobUrl = URL.createObjectURL(blob);
        if (vid) {
          vid.src = activeBlobUrl;
          vid.play().catch(() => {});
        }
        updateDownloadLink(assetId, activeBlobUrl);
        if (streamStatus) streamStatus.textContent = 'Ready (' + usedTransport + ')';
        if (streamBytes) streamBytes.textContent = formatMb(blob.size);
        if (transportTag) transportTag.textContent = 'Transport: ' + usedTransport;
      } else {
        const directUrl = BASE_URL + '/assets/' + encodeURIComponent(assetId);
        if (vid) {
          vid.src = directUrl;
          vid.play().catch(() => {});
        }
        updateDownloadLink(assetId, null);
        if (streamStatus) streamStatus.textContent = 'Direct stream URL ready';
        if (transportTag) transportTag.textContent = 'Transport: HTTP Direct';
      }
      initAudioVisualizer();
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

    // Live polling for generating takes
    if (TAKE_ID && (currentStatus === 'generating' || currentStatus === 'pending')) {
      const pollTimer = setInterval(async () => {
        try {
          const res = await fetch(BASE_URL + '/takes/' + encodeURIComponent(TAKE_ID));
          if (!res.ok) return;
          const data = await res.json();
          const t = data.take;
          if (!t) return;

          currentStatus = t.status;
          document.getElementById('statusBadge').className = 'status-badge status-' + t.status;
          document.getElementById('statusBadge').textContent = t.status;
          document.getElementById('progressBar').style.width = t.progress + '%';
          document.getElementById('progressStage').textContent = '⚡ GPU Pipeline: ' + (t.stage || t.status) + ' (' + t.progress + '%)';

          if (t.status === 'completed' && t.image) {
            clearInterval(pollTimer);
            document.getElementById('progressContainer').style.display = 'none';
            await loadAssetStream(t.image);
          }
        } catch (e) {
          console.warn('Poll error:', e);
        }
      }, 1500);
    }

    // Audio Visualizer Canvas
    function initAudioVisualizer() {
      const vid = document.getElementById('playerVideo');
      const canvas = document.getElementById('visualizerCanvas');
      if (!vid || !canvas || vid.dataset.vizBound === '1') return;
      vid.dataset.vizBound = '1';
      const ctx = canvas.getContext('2d');

      let audioCtx = null;
      let analyser = null;
      let dataArray = null;

      function setup() {
        if (audioCtx) return;
        try {
          audioCtx = new (window.AudioContext || window.webkitAudioContext)();
          const source = audioCtx.createMediaElementSource(vid);
          analyser = audioCtx.createAnalyser();
          analyser.fftSize = 64;
          source.connect(analyser);
          analyser.connect(audioCtx.destination);
          dataArray = new Uint8Array(analyser.frequencyBinCount);
          draw();
        } catch (e) {
          // Cross-origin audio restrictions or user interaction requirement
        }
      }

      function draw() {
        requestAnimationFrame(draw);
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

      vid.addEventListener('play', () => {
        setup();
        if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume();
      });
    }
    initAudioVisualizer();
  </script>
</body>
</html>`;
}

export function renderSequenceStitcherWidget(opts: WidgetOptions = {}): string {
  const baseUrl = opts.baseUrl || '';
  const takes = opts.takes || [];
  const selectedIds = new Set(opts.selectedTakeIds || []);

  const initialTakesJson = JSON.stringify(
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
    const BASE_URL = ${JSON.stringify(baseUrl)};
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
        info.innerHTML =
          '<div class="clip-title">' + (idx + 1) + '. ' + (clip.label || clip.id) + '</div>' +
          '<div class="clip-prompt">' + (clip.image ? clip.image : clip.status) + ' — ' + (clip.prompt || '') + '</div>';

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
        trimRow.innerHTML =
          '<div class="trim-input-group">' +
            '<span>Trim In:</span>' +
            '<input type="number" min="0" step="0.1" value="' + (clip.trim_start || 0) + '" class="trim-in-input" />s' +
          '</div>' +
          '<div class="trim-input-group">' +
            '<span>Trim Out:</span>' +
            '<input type="number" min="0" step="0.1" value="' + (clip.trim_end || 0) + '" class="trim-out-input" />s' +
          '</div>';

        const trimInInput = trimRow.querySelector('.trim-in-input');
        const trimOutInput = trimRow.querySelector('.trim-out-input');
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
        statusBanner.innerHTML = '✓ Master created: <strong>' + data.take.image + '</strong>';
        downloadContainer.innerHTML =
          '<a href="' + assetUrl + '" download style="display:inline-block;margin-top:12px;background:var(--emerald);color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:700;font-size:13px;">⬇ Download Master MP4</a>';
      } catch (err) {
        statusBanner.textContent = '✕ Error: ' + err.message;
      }
    });

    renderList();
  </script>
</body>
</html>`;
}
