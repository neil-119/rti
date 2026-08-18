<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import ContextPanel from './ContextPanel.svelte';
  import StageActions from './StageActions.svelte';
  import { state as wizard, validateBasics, showToast } from './state.svelte.ts';

  let showNameError = $state(false);

  function onContinue(): boolean {
    const valid = validateBasics(false);
    showNameError = !valid;
    if (!valid) showToast('Project name is required', 'Give your project a name before continuing.', 'error');
    return valid;
  }

  const contextItems = [
    { icon: 'edit', strong: 'Clear working title', p: 'Use a title your team can recognize quickly.' },
    { icon: 'sparkles', strong: 'Useful creative context', p: 'A concise description improves automatic visual suggestions.' },
  ];
</script>

<div class="stage-grid">
  <section class="panel stage-panel" aria-labelledby="stage-title">
    <div class="stage-heading">
      <h2 id="stage-title">Let's start with the basics</h2>
      <p>Give your project a memorable name and enough context for teammates—and RTI—to understand what you are making.</p>
    </div>
    <form class="form-stack" onsubmit={(e) => e.preventDefault()}>
      <div class="form-field">
        <div class="field-label-row">
          <label for="project-name">Project name</label>
          <span class="character-count">{wizard.projectName.length} / 80</span>
        </div>
        <input
          class="text-input {showNameError ? 'is-invalid' : ''}"
          id="project-name"
          name="projectName"
          type="text"
          maxlength="80"
          autocomplete="off"
          value={wizard.projectName}
          oninput={(e) => {
            wizard.projectName = (e.currentTarget as HTMLInputElement).value;
            showNameError = false;
          }}
          placeholder="e.g. Eclipse Protocol"
          aria-describedby="project-name-help project-name-error"
        />
        <p class="field-help" id="project-name-help">Choose a name that reflects the story, campaign, or creative vision.</p>
        {#if showNameError}
          <p class="field-error" id="project-name-error">A project name is required.</p>
        {/if}
      </div>
      <div class="form-field">
        <div class="field-label-row">
          <label for="project-description">Short description <span class="character-count">(optional)</span></label>
          <span class="character-count">{wizard.description.length} / 300</span>
        </div>
        <textarea
          class="textarea"
          id="project-description"
          name="projectDescription"
          maxlength="300"
          placeholder="A short description of the world, story, campaign, or outcome..."
          aria-describedby="project-description-help"
          value={wizard.description}
          oninput={(e) => (wizard.description = (e.currentTarget as HTMLTextAreaElement).value)}
        ></textarea>
        <p class="field-help" id="project-description-help">This helps collaborators understand the purpose of the project and helps RTI propose a relevant automatic thumbnail.</p>
      </div>
      <div class="info-card">
        <span class="info-icon"><Icon name="crown" size={20} /></span>
        <div><strong>You will choose an owner team next</strong><p>The owner team receives full lifecycle controls, including project settings, team access, archive, and deletion.</p></div>
      </div>
    </form>
    <StageActions step="basics" onBasicsContinue={onContinue} />
  </section>
  <ContextPanel
    title="A good project foundation"
    intro="Project details are used throughout the studio, from the project library to prototype suggestions."
    items={contextItems}
  />
</div>
