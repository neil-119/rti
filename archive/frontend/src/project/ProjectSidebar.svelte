<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { resolve } from '$app/paths';
  import { createEpisode, createSeason, state, selectScene, sceneFromScratch, setState } from './state.svelte.ts';

  const status = $derived(
    state.seasons.length === 0
      ? 'No seasons yet'
      : `${state.seasons.length} season${state.seasons.length === 1 ? '' : 's'} · ${state.episodes.length} episode${state.episodes.length === 1 ? '' : 's'}`,
  );

  const sceneRows = $derived(
    state.scenes.map((scene) => ({
      id: scene.id,
      label: scene.name || `Scene ${scene.number}`,
      active: scene.id === state.selectedSceneId,
    })),
  );
</script>

<aside class="project-sidebar">
  <div class="project-card">
    <div class="project-thumb"></div>
    <div class="project-title-row">
      <h2>{state.projectName}</h2>
      <a class="icon-button" href={resolve('/settings')} aria-label="Project settings"><Icon name="dots" size={15} /></a>
    </div>
    <div class="project-substatus"><span class="pill">Active</span><span>{status}</span></div>
  </div>
  <div class="project-section-label">Project overview</div>
  <a class="project-link active" href={resolve('/')}><Icon name="folder" size={15} />Dashboard</a>
  <a class="project-link" href={resolve('/projects')}><Icon name="chat" size={15} />Team</a>
  <a class="project-link" href={resolve('/settings')}><Icon name="settings" size={15} />Settings</a>
  <div class="project-section-label">Production</div>

  {#if state.currentState === 'empty'}
    <div class="tree">
      <div class="tree-row"><span><Icon name="folder" size={14} /></span>Production <span style="margin-left:auto"><Icon name="plus" size={14} /></span></div>
      <div class="tree-empty"><strong>No seasons yet</strong>Start by creating Season 1.</div>
    </div>
  {:else}
    {@const noEpisodes = state.episodes.length === 0}
    <div class="tree">
      <div class="tree-row {state.currentState === 'season' ? 'active' : ''}"><span style="display:flex;align-items:center;gap:6px;flex:1;cursor:pointer" role="button" tabindex="0" onclick={() => setState('season')} onkeydown={(e) => { if (e.key === 'Enter') setState('season'); }}><Icon name="folder" size={14} /><span>{state.seasons[0]?.name || 'Season'}</span></span><button class="icon-button" style="margin-left:auto" aria-label="Create Season" type="button" onclick={createSeason}><Icon name="plus" size={14} /></button></div>
      <div class="tree-indent">
        {#if noEpisodes}
          <div class="tree-empty"><strong>No episodes yet</strong>Add the first episode.</div>
        {:else}
          <div class="tree-row {state.currentState === 'pending' ? 'active' : ''}"><span style="display:flex;align-items:center;gap:6px;flex:1;cursor:pointer" role="button" tabindex="0" onclick={() => setState('pending')} onkeydown={(e) => { if (e.key === 'Enter') setState('pending'); }}><Icon name="clapper" size={13} /><span>{state.episodes[0]?.name || 'Episode'}</span></span><span style="margin-left:auto"><Icon name="dots" size={13} /></span></div>
          <div class="tree-indent">
            {#each sceneRows as row (row.id)}
              <button class="tree-row {row.active ? 'active' : ''}" type="button" onclick={() => void selectScene(row.id)}><Icon name="clapper" size={13} /><span>{row.label}</span></button>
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
