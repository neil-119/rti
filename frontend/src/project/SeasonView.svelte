<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import Tabs from './Tabs.svelte';
  import ModelPicker from './ModelPicker.svelte';
  import { createEpisode, prototype } from './state.svelte.ts';
  import { showProjectToast } from './toasts.svelte.ts';
</script>

<div class="page-head">
  <div><h1>Season 1</h1><p>Organize episodes to build your story, one chapter at a time.</p></div>
  <button class="button primary small" onclick={prototype}><Icon name="plus" size={15} /> Create Season</button>
</div>
<Tabs active="seasons" />
<div class="season-list">
  <div class="season-row">
    <div class="season-art"></div>
    <div><h3>Season 1</h3><p>0 episodes · 0 scenes · 0 takes</p></div>
    <button class="icon-button" onclick={prototype}><Icon name="down" size={14} /></button>
  </div>
</div>
<section class="panel episode-empty">
  <div class="empty-icon" style="width:58px;height:58px"><Icon name="clapper" size={28} /></div>
  <h2>This season has no episodes yet</h2>
  <p>Episodes act like storyboards — each one organizes scenes, characters, and action into a focused chapter.</p>
  <div class="create-columns">
    <div class="create-card"><h3>Create Episode</h3><p>Start with a blank episode and build it manually.</p><button class="button primary" onclick={createEpisode}><Icon name="plus" size={15} /> Create Episode</button></div>
    <div class="create-card"><h3>Create with AI <span class="pill">BETA</span></h3><p>Let RTI draft an episode structure from your story or idea.</p><ModelPicker id="episode" kind="story" label="Episode model" /><button class="button secondary" style="margin-top:10px" onclick={createEpisode}><Icon name="magic" size={15} /> Generate Episode</button></div>
  </div>
  <div class="ingest-row">
    <div><h3>Have a script or outline?</h3><p>Import your writing and let RTI split it into episodes and scenes.</p></div>
    <div class="ingest-actions"><ModelPicker id="ingest" kind="story" label="Story model" /><button class="button secondary small" onclick={() => showProjectToast('Ready to ingest', 'The selected file will be analyzed with the chosen model on a compatible runner.')}>Import Script or Text</button></div>
  </div>
</section>
