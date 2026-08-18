<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import type { Step } from './data.js';
  import { basicsValid, teamsValid, setStep, state as wizard, saveProjectForDashboard, goToProjects } from './state.svelte.ts';

  interface Props {
    step: Step;
    onBasicsContinue?: () => boolean;
    onTeamsContinue?: () => boolean;
  }
  let { step, onBasicsContinue = () => true, onTeamsContinue = () => true }: Props = $props();

  const isBasics = $derived(step === 'basics');
  const isReview = $derived(step === 'review');
  const valid = $derived(
    isBasics ? basicsValid() : step === 'teams' ? teamsValid() : true,
  );

  import { RtiApiClient } from '$lib/api/rti';
  import { showToast } from './state.svelte.ts';

  let creating = $state(false);

  async function createProject() {
    if (!validateAll()) return;
    creating = true;
    try {
      const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
      
      // Ensure we have a team. For now, use the first selected or create a default.
      let teamId = wizard.ownerTeamId;
      if (!teamId) {
        // The real backend requires a team_id. Let's create one.
        const team = await api.createTeam({ name: 'My Team' });
        teamId = team.id;
      }
      
      const project = await api.createProject({
        team_id: teamId,
        name: wizard.projectName || 'Untitled',
        description: wizard.description,
      });
      
      wizard.createdProject = {
        id: project.id,
        title: project.name,
        type: 'Project',
        updated: new Date(project.updated_at).toLocaleDateString(),
        progress: 0,
        image: '/assets/scifi-city.png',
        position: 'center',
        meta: 'Created just now'
      } as any;

      setStep('success');
    } catch (err: any) {
      showToast('Creation failed', err.message || 'Failed to create project', 'error');
    } finally {
      creating = false;
    }
  }

  function validateAll(): boolean {
    if (!onBasicsContinue()) return false;
    if (!onTeamsContinue()) return false;
    return true;
  }

  function backStep(): Step {
    const map: Partial<Record<Step, Step>> = {
      teams: 'basics',
      thumbnail: 'teams',
      review: 'thumbnail',
    };
    return (map[step] ?? 'basics') as Step;
  }

  function nextStep(): Step {
    const map: Partial<Record<Step, Step>> = {
      basics: 'teams',
      teams: 'thumbnail',
      thumbnail: 'review',
    };
    return (map[step] ?? 'review') as Step;
  }

  const showUseAuto = $derived(
    step === 'thumbnail' && wizard.thumbnailMode === 'upload' && !wizard.uploadedDataUrl && wizard.selectedSuggestion === null,
  );
</script>

<div class="stage-actions">
  <div>
    {#if isBasics}
      <button class="button button-ghost" type="button" onclick={goToProjects}>Cancel</button>
    {:else}
      <button class="button button-secondary" type="button" onclick={() => setStep(backStep())}>
        <Icon name="back" size={15} />Back
      </button>
    {/if}
  </div>
    <div class="stage-actions-right">
    {#if showUseAuto}
      <button class="button button-ghost" type="button" onclick={() => (wizard.thumbnailMode = 'auto')}>
        Use automatic thumbnail
      </button>
    {/if}
    {#if isReview}
      <button class="button button-primary" type="button" onclick={createProject} disabled={creating}>
        <span>{creating ? 'Creating...' : 'Create project'}</span><Icon name="arrow" size={15} />
      </button>
    {:else}
      <button
        class="button button-primary"
        type="button"
        onclick={() => {
          if (step === 'basics' && !onBasicsContinue()) return;
          if (step === 'teams' && !onTeamsContinue()) return;
          setStep(nextStep());
        }}
        disabled={!valid}
      >
        <span>Continue</span><Icon name="arrow" size={15} />
      </button>
    {/if}
  </div>
</div>
