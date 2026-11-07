<script lang="ts">
  import ProjectCard from './ProjectCard.svelte';
  import Icon from '$lib/components/Icon.svelte';
  import { showDashboardToast } from './toasts.svelte.ts';
  import type { Project } from '$lib/api/rti';

  interface Props {
    projects: Project[];
  }
  let { projects }: Props = $props();
</script>

<section class="panel section-panel projects-panel" aria-labelledby="recent-heading">
  <div class="section-heading">
    <div><span class="section-kicker">Recent projects</span><h2 id="recent-heading">Continue your work</h2></div>
    <button class="link-button" type="button" onclick={() => showDashboardToast('Opening all projects...')}>
      View all projects <Icon name="arrow" size={15} />
    </button>
  </div>
  <div class="project-grid">
    {#each projects as project (project.id)}
      <ProjectCard {project} />
    {/each}
  </div>
</section>
