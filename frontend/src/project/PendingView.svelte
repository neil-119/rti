<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import Tabs from './Tabs.svelte';
  import ModelPicker from './ModelPicker.svelte';
  import { scenes } from './data.js';
  import { setState, sceneFromScratch, prototype, selectedModelName } from './state.svelte.ts';
  import { showProjectToast } from './toasts.svelte.ts';
</script>

<div class="page-head">
  <div><h1>Season 1 <span style="color:#626b82">›</span> Episode 1</h1><p>0% complete · 4 scenes · ~28 expected shots</p></div>
</div>
<Tabs active="episodes" />
<div class="progress-line">
  <div class="progress-step done">Script ingested</div>
  <div class="progress-step active">Scenes planned</div>
  <div class="progress-step">Takes generated</div>
  <div class="progress-step">Review & refine</div>
</div>
<div class="callout">
  <div><h3>Scenes are planned and ready for take generation.</h3><p>The AI can generate multiple takes for each scene at scale. You can queue everything or work scene-by-scene.</p></div>
  <div class="callout-actions"><ModelPicker id="takes" kind="video" label="Take model" /><button class="button primary" onclick={() => showProjectToast('Generation queued', `RTI queued planned takes using ${selectedModelName('takes')}.`)}>Generate All Takes</button></div>
</div>
<div class="section-head">
  <h2>Scenes (4)</h2>
  <div class="section-head-controls"><ModelPicker id="scenes" kind="storyboard" label="Scene model" /><button class="ghost-button" onclick={sceneFromScratch}><Icon name="plus" size={14} /> Add Scene</button></div>
</div>
<section class="panel scene-table">
  {#each scenes as s}
    {@const statusClass = s.status.toLowerCase()}
    <div class="scene-row">
      <div class="drag">⋮⋮</div>
      <div class="scene-thumb" style="background-image:url('{s.image}');background-position:{s.pos}"></div>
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
