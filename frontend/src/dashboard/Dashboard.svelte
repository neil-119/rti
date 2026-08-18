<script lang="ts">
  import AppShell from '$lib/components/AppShell.svelte';
  import Hero from './Hero.svelte';
  import ProjectsPanel from './ProjectsPanel.svelte';
  import EmptyProjects from './EmptyProjects.svelte';
  import RunnerCard from './RunnerCard.svelte';
  import PlanCard from './PlanCard.svelte';
  import StartCreating from './StartCreating.svelte';
  import Onboarding from './Onboarding.svelte';
  import Toast from './Toast.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import { showDashboardToast } from './toasts.svelte.ts';
  import { createRtiApiClient, type Project } from '$lib/api/rti';
  import { onMount } from 'svelte';

  interface Props {
    search: URLSearchParams;
  }
  let { search }: Props = $props();

  const named = $derived((search.get('view') || search.get('variant') || search.get('state') || '').toLowerCase());
  const booleanFlag = $derived((search.get('newUser') || search.get('empty') || '').toLowerCase());
  
  let projects = $state<Project[]>([]);
  let loading = $state(true);
  let error = $state<string | null>(null);

  const view = $derived(
    ['new', 'empty', 'onboarding', 'first-run'].includes(named) ||
      ['1', 'true', 'yes', 'on'].includes(booleanFlag) ||
      (!loading && projects.length === 0)
      ? 'new'
      : 'returning',
  );

  onMount(async () => {
    try {
      const api = createRtiApiClient();
      projects = await api.listProjects();
    } catch (err: unknown) {
      error = err instanceof Error ? err.message : 'Failed to fetch projects';
    } finally {
      loading = false;
    }
  });

  const createdProjectName = $derived(search.get('created'));


  // Schedule the creation confirmation exactly once per distinct created value.
  $effect(() => {
    if (!createdProjectName) return;
    const timer = window.setTimeout(
      () => showDashboardToast(`${createdProjectName} was created and added to your recent projects.`),
      250,
    );
    return () => window.clearTimeout(timer);
  });
</script>

<AppShell scroll={false}>
  <main class="main scroll-view">
    <Hero {view} />
    {#if loading}
      <div style="padding: 40px; text-align: center; color: #8892b0;">Loading projects...</div>
    {:else if error}
      <div style="padding: 40px; text-align: center; color: #ff6b6b;">{error}</div>
    {:else if view === 'new'}
      <EmptyProjects />
    {:else}
      <ProjectsPanel {projects} />
    {/if}
    <div class="lower-grid">
      <RunnerCard {view} />
      <PlanCard />
    </div>
    {#if view === 'new'}
      <Onboarding />
    {:else}
      <StartCreating />
    {/if}
    <Footer />
  </main>
</AppShell>
<Toast />
