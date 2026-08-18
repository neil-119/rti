<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { goto } from '$app/navigation';
  import type { Project } from '$lib/api/rti';
  import { showDashboardToast } from './toasts.svelte.ts';

  interface Props {
    project: Project;
  }
  let { project }: Props = $props();

  function openProject(): void {
    goto(`/projects/${encodeURIComponent(project.id)}?state=takes&project=${encodeURIComponent(project.name)}`);
  }

  // Visual placeholders since backend doesn't store these yet
  const image = '/assets/scifi-city.png';
  const progress = 15;
  const updated = new Date(project.updated_at).toLocaleDateString();
  const meta = '1 Season · 3 Episodes';
  const type = 'Cinematic';
</script>

<div
  class="project-card"
  role="button"
  tabindex="0"
  onclick={openProject}
  onkeydown={(e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openProject();
    }
  }}
>
  <div
    class="project-art"
    style="background-image:url('{image}');background-position:center"
  >
    <div class="project-art-overlay"></div>
    <span class="project-type">{type}</span>
    <button
      class="project-menu icon-button"
      type="button"
      aria-label="Project options for {project.name}"
      onclick={(e) => {
        e.stopPropagation();
        showDashboardToast('Project actions would open here.');
      }}
    >
      <Icon name="dots" size={18} />
    </button>
  </div>
  <div class="project-body">
    <div class="project-title-row"><h3>{project.name}</h3><span>{progress}%</span></div>
    <p>Updated {updated}</p>
    <div class="project-progress" role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}>
      <span style="width:{progress}%"></span>
    </div>
    <div class="project-footer"><span>{meta}</span><span>Open <Icon name="arrow" size={14} /></span></div>
  </div>
</div>
