<script lang="ts">
  import './project.css';
  import GlobalSidebar from './GlobalSidebar.svelte';
  import ProjectSidebar from './ProjectSidebar.svelte';
  import Topbar from './Topbar.svelte';
  import Assistant from './Assistant.svelte';
  import EmptyView from './EmptyView.svelte';
  import SeasonView from './SeasonView.svelte';
  import PendingView from './PendingView.svelte';
  import TakesView from './TakesView.svelte';
  import SceneModal from './SceneModal.svelte';
  import SequencePreviewModal from './SequencePreviewModal.svelte';
  import CharacterModal from './CharacterModal.svelte';
  import Toast from './Toast.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import { initProject, state } from './state.svelte.ts';

  interface Props {
    search: URLSearchParams;
    projectId: string;
  }
  let { search, projectId }: Props = $props();

  // Restore project name/state from the route search on mount and on browser
  // Back/Forward. URL synchronization is event-driven in the state-transition
  // handler (setState) so it cannot overwrite a navigated-to URL or loop.
  $effect(() => {
    initProject(search, projectId);
  });
</script>

<div class="app-shell">
  <GlobalSidebar />
  <ProjectSidebar />
  <Topbar />
  <div class="workspace {state.assistantOpen ? 'has-assistant' : ''}">
    <main class="main">
      {#if state.loading}
        <div style="display: flex; justify-content: center; align-items: center; height: 100%;">
          <span>Loading Project...</span>
        </div>
      {:else if state.error}
        <div class="project-error" role="alert">{state.error}</div>
      {:else if state.currentState === 'empty'}
        <EmptyView />
      {:else if state.currentState === 'season'}
        <SeasonView />
      {:else if state.currentState === 'pending'}
        <PendingView />
      {:else}
        <TakesView />
      {/if}
      <Footer />
    </main>
  </div>
  {#if state.assistantOpen}
    <Assistant />
  {/if}
</div>
<SceneModal />
<SequencePreviewModal />
<CharacterModal />
<Toast />
