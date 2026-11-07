<script lang="ts">
  import { page } from '$app/state';
  import Dashboard from '../dashboard/Dashboard.svelte';
  import Homepage from '../homepage/Homepage.svelte';
  import { authState } from '../lib/auth/firebase.svelte';

  const search = $derived(page.url.searchParams);
</script>

<svelte:head>
  <title>RTI Studio</title>
</svelte:head>

{#if authState.user}
  <Dashboard {search} />
{:else}
  <Homepage />
{/if}
