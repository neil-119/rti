<script lang="ts">
  import { resolve } from '$app/paths';
</script>

<svelte:head><title>Choose a project · RTI Studio</title></svelte:head>

<main>
  <h1>Choose a project</h1>
  <p>This legacy route does not identify a project.</p>
  <a href={resolve('/projects')}>View projects</a>
</main>
