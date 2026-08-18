<script lang="ts">
  import './dashboard.css';
  import Sidebar from '$lib/components/Sidebar.svelte';
  import Topbar from './Topbar.svelte';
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
  import { RtiApiClient, type Project } from '$lib/api/rti';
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
      const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
      projects = await api.listProjects();
    } catch (err: any) {
      error = err.message || 'Failed to fetch projects';
    } finally {
      loading = false;
    }
  });

  const createdProjectName = $derived(search.get('created'));
  let menuOpen = $state(false);

  // Schedule the creation confirmation exactly once per distinct created value.
  $effect(() => {
    if (!createdProjectName) return;
    const timer = window.setTimeout(
      () => showDashboardToast(`${createdProjectName} was created and added to your recent projects.`),
      250,
    );
    return () => window.clearTimeout(timer);
  });

  function closeMenu(): void {
    menuOpen = false;
  }
</script>

<div class:menu-open={menuOpen}>
  <div class="app-shell">
    <Sidebar {view} onClose={closeMenu} />
    <div
      class="sidebar-backdrop"
      role="button"
      tabindex="-1"
      aria-label="Close navigation"
      onclick={closeMenu}
      onkeydown={(e) => {
        if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          closeMenu();
        }
      }}
    ></div>
    <div class="main-column">
      <Topbar onOpenMenu={() => (menuOpen = true)} />
      <main class="dashboard-main">
        <Hero {view} />
        {#if loading}
          <div style="padding: 40px; text-align: center; color: #8892b0;">Loading projects...</div>
        {:else if error}
          <div style="padding: 40px; text-align: center; color: #ff6b6b;">{error}</div>
        {:else if view === 'new'}
          <EmptyProjects />
        {:else}
          <ProjectsPanel projects={projects as any} />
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
    </div>
  </div>
  <Toast />
</div>
