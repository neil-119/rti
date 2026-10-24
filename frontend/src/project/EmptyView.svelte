<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import Tabs from './Tabs.svelte';
  import ModelPicker from './ModelPicker.svelte';
  import { state, createSeason, prototype, selectedModelName } from './state.svelte.ts';
  import { showProjectToast } from './toasts.svelte.ts';
</script>

<div class="page-head">
  <div><h1>{state.projectName}</h1><p>Seasons, episodes, scenes, and takes organize your story so RTI agents can orchestrate the production.</p></div>
  <button class="button secondary" onclick={prototype}>Project Settings</button>
</div>
<Tabs active="seasons" />
<section class="panel empty-hero">
  <div class="empty-icon"><Icon name="clapper" size={34} /></div>
  <h2>Create your first season</h2>
  <p>Seasons help you organize your story into chapters or acts. If you're making a movie, you may only need one season and one episode.</p>
  <div class="empty-actions"><button class="button primary" onclick={createSeason}><Icon name="plus" size={16} /> Create Season</button></div>
  <div class="inline-tip">For movies, RTI can automatically create Season 1 and Episode 1 so you can move directly into scenes.</div>
  <div class="ingest-row">
    <div class="ingest-text"><h3>Ingest your script or outline</h3><p>Use a local LLM to break your writing into seasons, episodes, scenes, and initial takes.</p></div>
    <div class="ingest-actions"><ModelPicker id="ingest" kind="story" label="Story model" /><button class="button secondary small" onclick={() => showProjectToast('Ready to ingest', `The selected file will be analyzed with ${selectedModelName('ingest')} on a compatible runner.`)}><Icon name="upload" size={15} /> Ingest Script or Text</button></div>
  </div>
</section>
