<script lang="ts">
  import { page } from '$app/state';
  import NewProject from '../../new-project/NewProject.svelte';

  const search = $derived(page.url.searchParams);
</script>

<svelte:head><title>New Project · RTI Studio</title></svelte:head>
<NewProject {search} />
