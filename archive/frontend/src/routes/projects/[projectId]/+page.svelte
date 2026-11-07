<script lang="ts">
  import { page } from '$app/state';
  import Project from '../../../project/Project.svelte';

  const search = $derived(page.url.searchParams);
  const projectId = $derived(page.params.projectId ?? '');
</script>

<svelte:head><title>Project · RTI Studio</title></svelte:head>
<Project {search} {projectId} />
