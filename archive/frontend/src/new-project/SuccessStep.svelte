<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { state, resolvedThumbnail, goToProjects } from './state.svelte.ts';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';

  const thumb = $derived(resolvedThumbnail());
  const name = $derived(state.projectName || 'Untitled project');

  function viewProject(): void {
    const projectId = state.createdProject?.id;
    if (!projectId) return;
    goto(resolve('/projects/[projectId]?state=takes', { projectId }));
  }
</script>

<section class="panel success-panel" aria-labelledby="success-title">
  <div class="success-content">
    <span class="success-burst"><Icon name="check" size={38} /></span>
    <h2 id="success-title">Project created!</h2>
    <p>{name} is ready. Its hierarchy metadata is available in the workspace; runner execution and collaboration invitations are not implemented yet.</p>
    <div class="success-project-card">
      <img src={thumb.src} alt="{name} thumbnail" style="object-position:{thumb.position}" />
      <div class="success-project-copy">
        <strong>{name}</strong>
        <span>{state.selectedTeamIds.length} team{state.selectedTeamIds.length === 1 ? '' : 's'} · {thumb.kind} thumbnail</span>
        <div class="success-actions">
          <button class="button button-primary" type="button" onclick={viewProject} disabled={!state.createdProject?.id}>View project <Icon name="arrow" size={15} /></button>
          <button class="button button-secondary" type="button" onclick={goToProjects}>Go to projects</button>
        </div>
      </div>
    </div>
  </div>
</section>
