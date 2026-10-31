<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import Tabs from './Tabs.svelte';
  import ModelPicker from './ModelPicker.svelte';
  import { scenes } from './data.js';
  import { state, setState, sceneFromScratch, prototype, selectedModelName, triggerRenderEpisode, openSequencePlayer } from './state.svelte.ts';
  import { showProjectToast } from './toasts.svelte.ts';

  function sanitizeCssUrl(raw?: string): string {
    if (!raw) return 'none';
    const trimmed = raw.trim();
    if (/^(javascript|vbscript|data:text\/html)/i.test(trimmed)) return 'none';
    const safe = trimmed.replace(/['"()\\;\r\n<>]/g, (c) => `\\${c.charCodeAt(0).toString(16)} `);
    return `url('${safe}')`;
  }

  function sanitizeCssPos(raw?: string): string {
    if (!raw) return 'center';
    return /^[a-zA-Z0-9%\s.-]+$/.test(raw) ? raw : 'center';
  }
</script>

<div class="page-head">
  <div><h1>Planning preview</h1><p>Prototype sample data below is not loaded from the backend.</p></div>
  <div style="display:flex; gap:8px;">
    <button class="button secondary small" onclick={openSequencePlayer} title="Live playback of all scenes">
      <Icon name="clapper" size={14} /> Preview Sequence
    </button>
    <button class="button primary small" onclick={triggerRenderEpisode} disabled={state.renderingEpisode} title="Stitch all scene takes into final episode video">
      {#if state.renderingEpisode}
        ⏳ Rendering Episode...
      {:else}
        🎬 Final Render Episode
      {/if}
    </button>
  </div>
</div>
<Tabs active="episodes" />
<div class="progress-line">
  <div class="progress-step done">Script ingested</div>
  <div class="progress-step active">Scenes planned</div>
  <div class="progress-step">Take metadata queued</div>
  <div class="progress-step">Review & refine</div>
</div>
<div class="callout">
  <div><h3>Bulk take execution is not implemented.</h3><p>This screen preserves the planning prototype; use the take view to queue one bounded metadata job against an authenticated runner.</p></div>
  <div class="callout-actions"><ModelPicker id="takes" kind="video" label="Prototype model" /><button class="button primary" onclick={() => showProjectToast('Unavailable', 'Bulk take queueing and model execution are not implemented.')}>Bulk Queue Unavailable</button></div>
</div>
<div class="section-head">
  <h2>Scenes (4)</h2>
  <div class="section-head-controls"><ModelPicker id="scenes" kind="storyboard" label="Scene model" /><button class="ghost-button" onclick={sceneFromScratch}><Icon name="plus" size={14} /> Add Scene</button></div>
</div>
<section class="panel scene-table">
  {#each scenes as s (s.id)}
    {@const statusClass = s.status.toLowerCase()}
    <div class="scene-row">
      <div class="drag">⋮⋮</div>
      <div class="scene-thumb" style:background-image={sanitizeCssUrl(s.image)} style:background-position={sanitizeCssPos(s.pos)}></div>
      <div class="scene-copy"><h3>Scene {s.id} <span class="pill">Planning</span></h3><strong>{s.slug}</strong><p>{s.desc}</p></div>
      <div class="metric"><span class="metric-caption">Expected Shots</span><strong>{s.shots} shots</strong></div>
      <div class="metric"><span class="metric-caption">Takes</span><span class="status {statusClass}">{s.takes} {s.takes === 1 ? 'take' : 'takes'} {s.status.toLowerCase()}</span><div class="model-meta">{selectedModelName('takes')}</div></div>
      <button class="icon-button" onclick={() => setState('takes')}><Icon name="chevron" size={14} /></button>
    </div>
  {/each}
</section>
<section class="panel queue-summary">
  <div class="queue-cell"><strong>4</strong><span>Scenes</span></div>
  <div class="queue-cell"><strong>~28</strong><span>Expected shots</span></div>
  <div class="queue-cell"><strong>7</strong><span>Takes planned</span></div>
  <div class="queue-cell"><strong style="color:#e7c95b">5</strong><span>Pending</span></div>
  <div class="queue-cell"><strong style="color:#c39cff">5</strong><span>Queued</span></div>
  <div class="queue-cell"><strong style="color:#6ce69c">0</strong><span>Generating</span></div>
  <button class="button secondary small" onclick={prototype}>View Queue</button>
</section>
