<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
</script>

<section class="panel section-panel projects-panel empty-projects-panel" aria-labelledby="projects-heading">
  <div class="section-heading">
    <div><span class="section-kicker">Projects</span><h2 id="projects-heading">Your projects</h2></div>
  </div>
  <div class="empty-state">
    <div class="empty-icon"><Icon name="empty" size={30} /></div>
    <h3>No projects yet</h3>
    <p>Create your first project, then return here to continue exactly where you left off.</p>
    <button class="button button-primary" type="button" onclick={() => goto(resolve('/new-project'))}>
      <Icon name="plus" size={18} /><span>Create your first project</span>
    </button>
  </div>
</section>
