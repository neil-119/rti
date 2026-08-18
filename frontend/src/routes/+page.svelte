<script lang="ts">
  import { page } from '$app/state';
  import Dashboard from '../dashboard/Dashboard.svelte';

  const search = $derived(page.url.searchParams);
</script>

<svelte:head><title>RTI Studio</title></svelte:head>
<Dashboard {search} />
