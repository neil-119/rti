<script lang="ts">
  import { onDestroy } from 'svelte';
  import './new-project.css';
  import Sidebar from '$lib/components/Sidebar.svelte';
  import MobileTopbar from './MobileTopbar.svelte';
  import Stepper from './Stepper.svelte';
  import BasicsStep from './BasicsStep.svelte';
  import TeamsStep from './TeamsStep.svelte';
  import ThumbnailStep from './ThumbnailStep.svelte';
  import ReviewStep from './ReviewStep.svelte';
  import SuccessStep from './SuccessStep.svelte';
  import TeamModal from './TeamModal.svelte';
  import Toast from './Toast.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import { initWizard, state as wizard } from './state.svelte.ts';

  interface Props {
    search: URLSearchParams;
  }
  let { search }: Props = $props();

  let sidebarOpen = $state(false);

  // Restore the full wizard state (step, demo, teams, etc.) whenever the route
  // search changes (mount and browser Back/Forward). Internal step navigation
  // updates the store directly and does not alter the search prop, so it is
  // not overwritten here.
  $effect(() => {
    void initWizard(search);
  });

  onDestroy(() => {
    document.body.classList.remove('modal-open');
  });

  const isSuccess = $derived(wizard.step === 'success');
</script>

<div class="app-shell">
  <Sidebar isOpen={sidebarOpen} onClose={() => (sidebarOpen = false)} />
  <div
    class="sidebar-backdrop"
    class:is-visible={sidebarOpen}
    role="button"
    tabindex="-1"
    aria-label="Close navigation"
    onclick={() => (sidebarOpen = false)}
    onkeydown={(e) => {
      if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        sidebarOpen = false;
      }
    }}
  ></div>
  <div class="main-column">
    <MobileTopbar onOpenMenu={() => (sidebarOpen = true)} />
    <main class="wizard-main">
      {#if !isSuccess}
        <div class="wizard-header">
          <div class="wizard-title-wrap">
            <h1>Create New Project</h1>
            <p>Set the foundation for a new RTI production.</p>
          </div>
          <span class="draft-status"><span class="status-dot"></span>Draft saved locally</span>
        </div>
        <Stepper />
      {/if}
      {#if wizard.step === 'basics'}
        <BasicsStep />
      {:else if wizard.step === 'teams'}
        <TeamsStep />
      {:else if wizard.step === 'thumbnail'}
        <ThumbnailStep />
      {:else if wizard.step === 'review'}
        <ReviewStep />
      {:else if wizard.step === 'success'}
        <SuccessStep />
      {/if}
      <Footer />
    </main>
  </div>
</div>
<TeamModal />
<Toast />
