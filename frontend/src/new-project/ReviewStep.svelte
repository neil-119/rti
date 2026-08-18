<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import StageActions from './StageActions.svelte';
  import { state as wizard, resolvedThumbnail, setStep } from './state.svelte.ts';

  const thumb = $derived(resolvedThumbnail());
  const selectedTeams = $derived(wizard.teams.filter((team) => wizard.selectedTeamIds.includes(team.id)));
  const owner = $derived(wizard.teams.find((team) => team.id === wizard.ownerTeamId));
</script>

<div class="stage-grid single-column">
  <section class="panel stage-panel" aria-labelledby="stage-title">
    <div class="stage-heading">
      <h2 id="stage-title">Review your project</h2>
      <p>Make sure everything looks right before RTI creates the workspace and applies team access.</p>
    </div>
    <div class="review-layout">
      <div class="review-thumbnail">
        <img src={thumb.src} alt="Project thumbnail preview" style="object-position:{thumb.position}" />
        <span class="review-thumbnail-overlay"></span>
        <span class="review-thumbnail-label"><Icon name={thumb.kind === 'Automatic' ? 'sparkles' : 'image'} size={14} />{thumb.kind} thumbnail</span>
      </div>
      <div class="review-details">
        <div class="review-block">
          <div class="review-label"><span>Project name</span><button class="review-edit" type="button" onclick={() => setStep('basics')}>Edit</button></div>
          <h3>{wizard.projectName || 'Untitled project'}</h3>
        </div>
        <div class="review-block">
          <div class="review-label"><span>Description</span><button class="review-edit" type="button" onclick={() => setStep('basics')}>Edit</button></div>
          <p>{wizard.description || 'No description provided.'}</p>
        </div>
        <div class="review-block">
          <div class="review-label"><span>Teams</span><button class="review-edit" type="button" onclick={() => setStep('teams')}>Edit</button></div>
          <div class="review-team-list">
            {#if selectedTeams.length}
              {#each selectedTeams as team}
                <div class="review-team-row">
                  <span class="mini-team-icon"><Icon name={team.icon} size={14} /></span>
                  <span>{team.name}</span>
                  {#if team.id === owner?.id}<span class="owner-pill"><Icon name="crown" size={10} />Owner</span>{/if}
                </div>
              {/each}
            {:else}
              <p>No team selected.</p>
            {/if}
          </div>
        </div>
        <div class="review-block">
          <div class="review-label"><span>Thumbnail</span><button class="review-edit" type="button" onclick={() => setStep('thumbnail')}>Edit</button></div>
          <p>{thumb.label}</p>
        </div>
      </div>
    </div>
    <StageActions step="review" />
  </section>
</div>
