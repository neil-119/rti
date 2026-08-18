<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { scenes } from './data.js';
  import { createEpisode, createSeason, state, setState, sceneFromScratch } from './state.svelte.ts';

  const status = $derived(
    state.currentState === 'empty'
      ? 'No seasons yet'
      : state.currentState === 'season'
        ? '1 season · 0 episodes'
        : 'Season 1 · Episode 1',
  );

  const sceneRows = $derived(
    state.currentState === 'pending' || state.currentState === 'takes'
      ? scenes
          .slice(0, state.currentState === 'pending' ? 3 : 4)
          .map((s) => ({
            id: s.id,
            active: state.currentState === 'takes' && s.id === 4,
            pending: state.currentState === 'pending',
          }))
      : [],
  );
</script>

<aside class="project-sidebar">
  <div class="project-card">
    <div class="project-thumb"></div>
    <div class="project-title-row">
      <h2>{state.projectName}</h2>
      <a class="icon-button" href="/settings" aria-label="Project settings"><Icon name="dots" size={15} /></a>
    </div>
    <div class="project-substatus"><span class="pill">Active</span><span>{status}</span></div>
  </div>
  <div class="project-section-label">Project overview</div>
  <a class="project-link active" href="/"><Icon name="folder" size={15} />Dashboard</a>
  <a class="project-link" href="/projects"><Icon name="chat" size={15} />Team</a>
  <a class="project-link" href="/settings"><Icon name="settings" size={15} />Settings</a>
  <div class="project-section-label">Production</div>

  {#if state.currentState === 'empty'}
    <div class="tree">
      <div class="tree-row"><span><Icon name="folder" size={14} /></span>Production <span style="margin-left:auto"><Icon name="plus" size={14} /></span></div>
      <div class="tree-empty"><strong>No seasons yet</strong>Start by creating Season 1.</div>
    </div>
  {:else}
    {@const noEpisodes = state.currentState === 'season'}
    <div class="tree">
      <div class="tree-row {state.currentState === 'season' ? 'active' : ''}"><Icon name="folder" size={14} /><span>Season 1</span><span style="margin-left:auto"><Icon name="plus" size={14} /></span></div>
      <div class="tree-indent">
        {#if noEpisodes}
          <div class="tree-empty"><strong>No episodes yet</strong>Add the first episode.</div>
        {:else}
          <div class="tree-row {state.currentState === 'pending' ? 'active' : ''}"><Icon name="clapper" size={13} /><span>Episode 1</span><span style="margin-left:auto"><Icon name="dots" size={13} /></span></div>
          <div class="tree-indent">
            {#each sceneRows as row}
              <button class="tree-row {row.active ? 'active' : ''}" type="button" onclick={() => setState('takes')}><Icon name="clapper" size={13} /><span>Scene {row.id}</span>{#if row.pending}<span class="status-dot"></span>{/if}</button>
            {/each}
            <button class="tree-row tree-action" type="button" onclick={sceneFromScratch}><Icon name="plus" size={13} /> Add Scene</button>
          </div>
          <button class="tree-row tree-action" type="button" onclick={createEpisode}><Icon name="plus" size={13} /> Add Episode</button>
        {/if}
      </div>
      <button class="tree-row tree-action" type="button" onclick={createSeason}><Icon name="plus" size={13} /> Add Season</button>
    </div>
  {/if}
</aside>
