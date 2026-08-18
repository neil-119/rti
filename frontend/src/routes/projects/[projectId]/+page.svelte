<script lang="ts">
  import { page } from '$app/state';
  import Project from '../../../project/Project.svelte';

  const search = $derived(page.url.searchParams);
  const projectName = $derived(
    search.get('project') || decodeURIComponent(page.params.projectId ?? 'project').replaceAll('-', ' '),
  );
</script>

<svelte:head><title>{projectName} · RTI Studio</title></svelte:head>
<Project {search} {projectName} />
