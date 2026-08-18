<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { state, resolvedThumbnail, goToProjects } from './state.svelte.ts';
  import { goto } from '$app/navigation';

  const thumb = $derived(resolvedThumbnail());
  const name = $derived(state.projectName || 'Untitled project');

  function viewProject(): void {
    const title = state.createdProject?.title || state.projectName || 'New project';
    const projectId = encodeURIComponent(title.toLowerCase().replaceAll(/[^a-z0-9]+/g, '-'));
    goto(`/projects/${projectId}?state=empty&project=${encodeURIComponent(title)}`);
  }
</script>

<section class="panel success-panel" aria-labelledby="success-title">
  <div class="success-content">
    <span class="success-burst"><Icon name="check" size={38} /></span>
    <h2 id="success-title">Project created!</h2>
    <p>{name} is ready. You can now start creating, invite collaborators through the selected teams, and organize every take in one workspace.</p>
    <div class="success-project-card">
      <img src={thumb.src} alt="{name} thumbnail" style="object-position:{thumb.position}" />
      <div class="success-project-copy">
        <strong>{name}</strong>
        <span>{state.selectedTeamIds.length} team{state.selectedTeamIds.length === 1 ? '' : 's'} · {thumb.kind} thumbnail</span>
        <div class="success-actions">
          <button class="button button-primary" type="button" onclick={viewProject}>View project <Icon name="arrow" size={15} /></button>
          <button class="button button-secondary" type="button" onclick={goToProjects}>Go to projects</button>
        </div>
      </div>
    </div>
  </div>
</section>
