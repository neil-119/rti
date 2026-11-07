<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import type { Step } from './data.js';
  import {
    basicsValid,
    teamsValid,
    setStep,
    state as wizard,
    goToProjects,
    resolvedThumbnail,
    showToast,
  } from './state.svelte.ts';
  import { createRtiApiClient } from '$lib/api/rti';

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

  let creating = $state(false);

  async function createProject() {
    if (!validateAll()) return;
    creating = true;
    try {
      const api = createRtiApiClient();
      const teamId = wizard.ownerTeamId;
      if (!teamId || !wizard.teams.some((team) => team.id === teamId)) {
        throw new Error('Select a real owner team before creating the project.');
      }
      
      const project = await api.createProject({
        team_id: teamId,
        name: wizard.projectName || 'Untitled',
        description: wizard.description,
      });
      const thumbnail = resolvedThumbnail();
      wizard.createdProject = {
        id: project.id,
        title: project.name,
        description: project.description || '',
        type: 'Project',
        updated: new Date(project.updated_at).toLocaleDateString(),
        meta: 'Project metadata created',
        progress: 0,
        image: thumbnail.src,
        position: thumbnail.position,
        teamIds: [teamId],
        ownerTeamId: teamId,
        createdAt: project.created_at,
      };

      setStep('success');
    } catch (err) {
      showToast('Creation failed', err instanceof Error ? err.message : 'Failed to create project', 'error');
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
