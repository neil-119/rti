<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import ContextPanel from './ContextPanel.svelte';
  import StageActions from './StageActions.svelte';
  import { state as wizard, toggleTeam, setOwner, openTeamModal, validateTeams, showToast } from './state.svelte.ts';

  const selectedCount = $derived(wizard.selectedTeamIds.length);
  let showError = $state(false);

  function addFirstTeam(): void {
    openTeamModal();
  }

  function onContinue(): boolean {
    const valid = validateTeams(false);
    showError = !valid;
    return valid;
  }

  const contextItems = [
    { icon: 'crown', strong: 'Owner team', p: 'Can manage settings, memberships, archive, transfer, and project deletion.' },
    { icon: 'users', strong: 'Additional teams', p: 'Collaborate according to roles and permissions configured by the owner team.' },
  ];
</script>

<div class="stage-grid">
  <section class="panel stage-panel" aria-labelledby="stage-title">
    <div class="stage-heading">
      <h2 id="stage-title">Add teams to your project</h2>
      <p>Select one or more teams. Exactly one selected team must be the owner and will manage the project lifecycle.</p>
    </div>
    <div class="teams-toolbar">
      <span>{selectedCount ? `${selectedCount} team${selectedCount === 1 ? '' : 's'} selected` : 'No teams selected yet'}</span>
      <button class="button button-secondary" type="button" onclick={openTeamModal}>
        <Icon name="plus" size={16} /><span>Create new team</span>
      </button>
    </div>
    {#if wizard.teams.length}
      <div class="team-list" role="group" aria-label="Available teams">
        {#each wizard.teams as team (team.id)}
          {@const selected = wizard.selectedTeamIds.includes(team.id)}
          {@const owner = wizard.ownerTeamId === team.id}
          <article class="team-card {selected ? 'is-selected' : ''}" data-team-id={team.id}>
            <span class="team-icon"><Icon name={team.icon} size={21} /></span>
            <div class="team-card-copy">
              <div class="team-name-row">
                <strong>{team.name}</strong>
                {#if owner}<span class="owner-pill"><Icon name="crown" size={11} />Owner</span>{/if}
              </div>
              <p>{team.description || 'Project collaborator'}</p>
            </div>
            <div class="team-controls">
              <label class="owner-toggle {selected ? '' : 'is-disabled'}" title="Set this team as the project owner">
                <input
                  type="radio"
                  name="owner-team"
                  value={team.id}
                  checked={owner}
                  disabled={!selected}
                  onchange={() => setOwner(team.id)}
                />
                <span>Owner</span>
              </label>
              <label class="selection-toggle" title={selected ? 'Remove team' : 'Add team'}>
                <input
                  type="checkbox"
                  value={team.id}
                  checked={selected}
                  onchange={(e) => toggleTeam(team.id, (e.currentTarget as HTMLInputElement).checked)}
                />
                <span class="selection-visual"><Icon name="check" size={14} /></span>
              </label>
            </div>
          </article>
        {/each}
      </div>
    {:else}
      <div class="team-empty">
        <div>
          <span class="team-empty-icon"><Icon name="users" size={27} /></span>
          <h3>No teams exist yet</h3>
          <p>Create the first team for this organization. It will be selected automatically and can become the owner of this project.</p>
          <button class="button button-primary" type="button" onclick={addFirstTeam}>
            <Icon name="plus" size={17} /><span>Create your first team</span>
          </button>
        </div>
      </div>
    {/if}
    {#if showError}
      <p class="field-error" id="team-selection-error">Select at least one team and assign an owner.</p>
    {/if}
    <StageActions step="teams" onTeamsContinue={onContinue} />
  </section>
  <ContextPanel
    title="Teams and ownership"
    intro="Teams provide project access. Ownership is an explicit lifecycle responsibility, not merely a label."
    items={contextItems}
    linkLabel="Learn about roles and permissions"
    onLink={() => showToast('Prototype link', 'This destination will be connected in a later implementation pass.')}
  />
</div>
