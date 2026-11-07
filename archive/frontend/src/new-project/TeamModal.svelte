<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { iconChoices } from './data.js';
  import { state as wizard, createTeam, closeTeamModal, showToast } from './state.svelte.ts';

  let nameInput = $state<HTMLInputElement | null>(null);
  let showNameError = $state(false);
  let submitting = $state(false);

  $effect(() => {
    if (wizard.modalOpen) {
      requestAnimationFrame(() => nameInput?.focus());
    }
  });

  async function submit(): Promise<void> {
    if (!wizard.newTeamName.trim()) {
      showNameError = true;
      nameInput?.focus();
      return;
    }
    if (submitting) return;
    submitting = true;
    try {
      await createTeam();
    } finally {
      submitting = false;
    }
  }

  $effect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && wizard.modalOpen) closeTeamModal();
      if (wizard.modalOpen && e.key === 'Tab') trapFocus(e);
    };
    window.addEventListener('keydown', onKey);
    document.body.classList.toggle('modal-open', wizard.modalOpen);
    return () => {
      window.removeEventListener('keydown', onKey);
      document.body.classList.remove('modal-open');
    };
  });

  function trapFocus(e: KeyboardEvent): void {
    const modal = document.querySelector('.modal') as HTMLElement | null;
    if (!modal) return;
    const focusable = [
      ...modal.querySelectorAll<HTMLElement>('button:not([disabled]), input:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'),
    ];
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }
</script>

{#if wizard.modalOpen}
  <div
    class="modal-backdrop"
    role="button"
    tabindex="-1"
    aria-label="Close dialog"
    onclick={(e) => e.target === e.currentTarget && closeTeamModal()}
    onkeydown={(e) => {
      if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) {
        e.preventDefault();
        closeTeamModal();
      }
    }}
  >
    <div class="modal" role="dialog" aria-modal="true" aria-labelledby="team-modal-title" aria-describedby="team-modal-description">
      <div class="modal-header">
        <div><h2 id="team-modal-title">Create New Team</h2><p id="team-modal-description">Add a team to your organization, then use it on this project.</p></div>
        <button class="icon-button" type="button" onclick={closeTeamModal} aria-label="Close dialog"><Icon name="close" size={20} /></button>
      </div>
      <form class="modal-form" onsubmit={(e) => {
        e.preventDefault();
        void submit();
      }}>
        <div class="form-field">
          <div class="field-label-row"><label for="team-name">Team name</label><span class="character-count">{wizard.newTeamName.length} / 80</span></div>
          <input
            class="text-input {showNameError ? 'is-invalid' : ''}"
            id="team-name"
            name="teamName"
            type="text"
            maxlength="80"
            value={wizard.newTeamName}
            placeholder="e.g. Starlight VFX"
            autocomplete="off"
            bind:this={nameInput}
            oninput={(e) => {
              wizard.newTeamName = (e.currentTarget as HTMLInputElement).value;
              showNameError = false;
            }}
            aria-describedby="team-name-error"
          />
          {#if showNameError}
            <p class="field-error" id="team-name-error">A team name is required.</p>
          {/if}
        </div>
        <div class="form-field">
          <div class="field-label-row"><label for="team-description">Team description <span class="character-count">(optional)</span></label><span class="character-count">{wizard.newTeamDescription.length} / 200</span></div>
          <textarea
            class="textarea"
            id="team-description"
            name="teamDescription"
            maxlength="200"
            placeholder="What does this team do?"
            value={wizard.newTeamDescription}
            oninput={(e) => (wizard.newTeamDescription = (e.currentTarget as HTMLTextAreaElement).value)}
          ></textarea>
        </div>
        <div class="form-field">
          <div class="field-label-row"><span class="label">Team icon</span></div>
          <div class="icon-options" role="group" aria-label="Choose a team icon">
            {#each iconChoices as choice (choice)}
              <button
                class="icon-option {wizard.newTeamIcon === choice ? 'is-selected' : ''}"
                type="button"
                aria-pressed={wizard.newTeamIcon === choice}
                onclick={() => {
                  wizard.newTeamIcon = choice;
                  nameInput?.focus();
                }}
              >
                <Icon name={choice} size={21} />
              </button>
            {/each}
          </div>
          <p class="field-help">The team icon can be changed later.</p>
        </div>
        <div class="modal-actions">
          <button class="button button-secondary" type="button" onclick={closeTeamModal}>Cancel</button>
          <button class="button button-primary" type="submit" disabled={submitting}><Icon name="plus" size={16} />{submitting ? 'Creating…' : 'Create team'}</button>
        </div>
      </form>
    </div>
  </div>
{/if}
