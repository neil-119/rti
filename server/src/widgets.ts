import { TakeRecord } from './db.js';

export interface WidgetOptions {
  baseUrl?: string;
  takes?: TakeRecord[];
  selectedTakeIds?: string[];
  defaultPrompt?: string;
  defaultLabel?: string;
  take?: TakeRecord | null;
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

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RTI — Take Configuration Widget</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0c0e14;
      --panel: #141824;
      --border: #262d42;
      --accent: #6366f1;
      --accent-hover: #818cf8;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --ok: #10b981;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .card {
      max-width: 780px;
      margin: 0 auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      box-shadow: 0 14px 34px rgba(0, 0, 0, 0.4);
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 16px;
    }
    .header h2 {
      margin: 0;
      font-size: 18px;
      font-weight: 600;
    }
    .badge {
      font-size: 11px;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.14);
      color: var(--ok);
      border: 1px solid rgba(16, 185, 129, 0.35);
      font-weight: 600;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 14px;
      margin-bottom: 14px;
    }
    label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
      font-weight: 500;
    }
    input, select, textarea {
      width: 100%;
      padding: 10px 12px;
      background: #0d1018;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      font-size: 13px;
      font-family: inherit;
    }
    textarea { min-height: 92px; resize: vertical; }
    .actions {
      display: flex;
      justify-content: flex-end;
      gap: 10px;
      margin-top: 16px;
    }
    button {
      background: var(--accent);
      color: white;
      border: none;
      padding: 10px 18px;
      border-radius: 8px;
      font-weight: 600;
      cursor: pointer;
      font-size: 13px;
    }
    button:hover { background: var(--accent-hover); }
    .status {
      margin-top: 14px;
      font-size: 13px;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <h2>Configure &amp; Dispatch Take</h2>
      <span class="badge">.safetensors Enforced</span>
    </div>
    <form id="takeForm">
      <div class="grid">
        <div>
          <label for="label">Shot Label</label>
          <input id="label" name="label" value="${escapeHtml(defaultLabel)}" required />
        </div>
        <div>
          <label for="preset">Model Preset (.safetensors)</label>
          <select id="preset" name="preset">
            <option value="minimax-h3-fl2va-int8.safetensors">MiniMax H3 Video+Audio (INT8 .safetensors)</option>
            <option value="sdxl-base-1.0.safetensors">SDXL 1.0 Keyframe (.safetensors)</option>
          </select>
        </div>
      </div>
      <div style="margin-bottom: 14px;">
        <label for="prompt">Director Prompt (Supports Act 1 -> Act 2 -> Act 3 multi-beat choreography)</label>
        <textarea id="prompt" name="prompt" placeholder="Describe the action, camera framing, lighting, and audio cues..." required>${escapeHtml(defaultPrompt)}</textarea>
      </div>
      <div class="grid">
        <div>
          <label for="referenceImage">Character / Style Reference Asset (optional)</label>
          <input id="referenceImage" name="referenceImage" placeholder="trump_cartoon_pokemon_ref.png" />
        </div>
        <div>
          <label for="referenceAudio">Voice / Lip-Sync Audio Asset (optional)</label>
          <input id="referenceAudio" name="referenceAudio" placeholder="trump_pokemon_8s_audio.wav" />
        </div>
      </div>
      <div class="actions">
        <button type="submit">Dispatch Take to Local Runner</button>
      </div>
      <div id="statusBox" class="status"></div>
    </form>
  </div>
  <script>
    const BASE_URL = ${JSON.stringify(baseUrl)};
    document.getElementById('takeForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const statusBox = document.getElementById('statusBox');
      statusBox.textContent = 'Dispatching job to runner...';
      const label = document.getElementById('label').value;
      const prompt = document.getElementById('prompt').value;
      const preset = document.getElementById('preset').value;
      const refImg = document.getElementById('referenceImage').value.trim();
      const refAud = document.getElementById('referenceAudio').value.trim();

      const payload = {
        model_id: preset,
        weights_format: 'safetensors'
      };
      if (refImg) payload.reference_image_paths = [refImg];
      if (refAud) payload.reference_audio_path = refAud;

      try {
        const res = await fetch(BASE_URL + '/takes', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ label, prompt, action: 'Generate', payload })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Failed to dispatch take');
        statusBox.innerHTML = 'Take queued: <strong>' + data.id + '</strong> (<a style="color:#818cf8" href="' + BASE_URL + '/widgets/take-player?take_id=' + data.id + '">Open Player</a>)';
      } catch (err) {
        statusBox.textContent = 'Error: ' + err.message;
      }
    });
  </script>
</body>
</html>`;
}

export function renderTakePlayerWidget(opts: WidgetOptions = {}): string {
  const baseUrl = opts.baseUrl || '';
  const take = opts.take;
  const assetUrl = take?.image ? `${baseUrl}/assets/${encodeURIComponent(take.image)}` : '';

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RTI — Take Player Widget</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0c0e14;
      --panel: #141824;
      --border: #262d42;
      --accent: #6366f1;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .card {
      max-width: 820px;
      margin: 0 auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
    }
    video {
      width: 100%;
      max-height: 460px;
      background: #000;
      border-radius: 10px;
      margin: 14px 0;
    }
    .meta {
      font-size: 13px;
      color: var(--muted);
      line-height: 1.5;
    }
    .toolbar {
      display: flex;
      gap: 10px;
      margin-top: 14px;
    }
    a.btn {
      display: inline-block;
      background: var(--accent);
      color: #fff;
      text-decoration: none;
      padding: 9px 15px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
    }
  </style>
</head>
<body>
  <div class="card">
    <h2 style="margin:0 0 6px 0;">${escapeHtml(take ? take.label : 'Take Preview')}</h2>
    <div class="meta">
      Status: <strong>${escapeHtml(take ? take.status : 'unknown')}</strong>
      ${take?.stage ? ` • Stage: ${escapeHtml(take.stage)}` : ''}
      • Progress: ${take ? take.progress : 0}%
    </div>
    ${
      assetUrl
        ? `<video controls autoplay loop playsinline src="${escapeHtml(assetUrl)}"></video>`
        : `<div style="padding:40px;text-align:center;border:1px dashed var(--border);border-radius:10px;margin:14px 0;color:var(--muted);">Media is still generating or no asset attached yet.</div>`
    }
    <div class="meta"><strong>Prompt:</strong> ${escapeHtml(take ? take.prompt : '')}</div>
    <div class="toolbar">
      <a class="btn" href="${baseUrl}/widgets/sequence-stitcher">Open Sequence Stitcher</a>
      ${assetUrl ? `<a class="btn" style="background:#374151" href="${escapeHtml(assetUrl)}" download>Download MP4</a>` : ''}
    </div>
  </div>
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
      --ok: #10b981;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 22px;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .container {
      max-width: 1080px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 20px;
    }
    @media (max-width: 860px) {
      .container { grid-template-columns: 1fr; }
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    h2 {
      margin: 0 0 6px 0;
      font-size: 18px;
      font-weight: 600;
    }
    .sub {
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 16px;
    }
    .clip-list {
      display: flex;
      flex-direction: column;
      gap: 10px;
      max-height: 460px;
      overflow-y: auto;
    }
    .clip-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 14px;
      border-radius: 10px;
      background: var(--panel-2);
      border: 1px solid var(--border);
    }
    .clip-item.selected {
      border-color: var(--accent);
      background: rgba(99, 102, 241, 0.11);
    }
    .clip-info {
      flex: 1;
      min-width: 0;
    }
    .clip-title {
      font-weight: 600;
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
      padding: 5px 9px;
      cursor: pointer;
      font-size: 12px;
    }
    button.icon-btn:hover { background: #2e3750; }
    .controls-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 16px;
    }
    label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 5px;
    }
    input, select {
      width: 100%;
      padding: 9px 11px;
      background: #0d1018;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      font-size: 13px;
    }
    .primary-btn {
      width: 100%;
      margin-top: 16px;
      background: var(--accent);
      color: #fff;
      border: none;
      padding: 12px 18px;
      border-radius: 9px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
    }
    .primary-btn:hover { background: var(--accent-hover); }
    video {
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #000;
      border-radius: 10px;
      margin-bottom: 12px;
    }
    .status-banner {
      margin-top: 12px;
      padding: 10px 12px;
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
      <div class="sub">Select and reorder your preferred generated takes, then stitch them into a single master MP4.</div>
      <div id="clipList" class="clip-list"></div>

      <div class="controls-row">
        <div>
          <label for="stitchLabel">Output Master Title</label>
          <input id="stitchLabel" value="Stitched Master Cut" />
        </div>
        <div>
          <label for="transitionMode">Transition Style</label>
          <select id="transitionMode">
            <option value="cut">Clean Cut (Zero-Blend Instant Cut)</option>
            <option value="crossfade">Smooth Crossfade (0.25s)</option>
          </select>
        </div>
      </div>

      <button id="stitchBtn" class="primary-btn">Render Final Stitched MP4</button>
      <div id="statusBanner" class="status-banner">Ready to stitch selected takes.</div>
    </div>

    <div class="panel">
      <h2>Master Preview Player</h2>
      <div class="sub">Preview individual clips or play the stitched master output directly.</div>
      <video id="previewPlayer" controls playsinline></video>
      <div id="previewCaption" class="sub">Select a clip or render a stitched master to preview.</div>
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
        clipListEl.innerHTML = '<div style="padding:24px;text-align:center;color:var(--muted);border:1px dashed var(--border);border-radius:10px;">No takes found yet. Generate takes via MCP or the Take Config widget first.</div>';
        return;
      }
      clipListEl.innerHTML = '';
      clips.forEach((clip, idx) => {
        const row = document.createElement('div');
        row.className = 'clip-item' + (clip.selected ? ' selected' : '');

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
            previewPlayer.play().catch(() => {});
            previewCaption.textContent = 'Previewing clip: ' + clip.label;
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

        row.appendChild(checkbox);
        row.appendChild(info);
        row.appendChild(ctrls);
        clipListEl.appendChild(row);
      });
    }

    document.getElementById('stitchBtn').addEventListener('click', async () => {
      const selectedTakeIds = clips.filter((c) => c.selected).map((c) => c.id);
      if (selectedTakeIds.length === 0) {
        statusBanner.textContent = 'Please select at least 1 completed take to stitch.';
        return;
      }
      const label = document.getElementById('stitchLabel').value || 'Stitched Master Cut';
      const transition = document.getElementById('transitionMode').value;
      statusBanner.textContent = 'Rendering stitched MP4 via FFmpeg...';

      try {
        const res = await fetch(BASE_URL + '/takes/stitch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            take_ids: selectedTakeIds,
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
        previewCaption.textContent = 'Playing Stitched Master: ' + data.take.label;
        statusBanner.textContent = 'Stitched master created (' + data.take.image + ')!';
        downloadContainer.innerHTML =
          '<a href="' + assetUrl + '" download style="display:inline-block;margin-top:8px;background:#10b981;color:#fff;padding:9px 15px;border-radius:8px;text-decoration:none;font-weight:600;font-size:13px;">Download Stitched Master MP4</a>';
      } catch (err) {
        statusBanner.textContent = 'Error: ' + err.message;
      }
    });

    renderList();
  </script>
</body>
</html>`;
}
