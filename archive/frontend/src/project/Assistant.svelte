<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import ModelPicker from './ModelPicker.svelte';
  import { state, selectedModelName, toggleAssistant } from './state.svelte.ts';
  import { showProjectToast as toast } from './toasts.svelte.ts';

  const stateText = $derived(
    `Workflow suggestions for the ${state.currentState} view are a UI prototype and do not invoke a model.`,
  );

  const actions = $derived(
    state.currentState === 'empty'
      ? ['Create Season 1', 'Create an episode', 'Ingest my script', 'Suggest a story structure']
      : state.currentState === 'season'
        ? ['Create first episode', 'Generate episode outline', 'Break down a script', 'Suggest episode ideas']
        : state.currentState === 'pending'
          ? ['Generate takes for all scenes', 'Refine scene descriptions', 'Suggest shot ideas', 'Reorder scenes']
          : ['Create 5 alternate takes', 'Suggest better camera angles', 'Improve continuity', 'Generate a transition'],
  );
</script>

<aside class="assistant">
  <div class="assistant-head">
    <h2>AI Assistant <span class="pill">BETA</span></h2>
    <button class="icon-button" onclick={toggleAssistant}><Icon name="close" size={15} /></button>
  </div>
  <div class="assistant-card">
    <div class="ai-avatar">RTI</div>
    <p>{stateText}</p>
    <ModelPicker id="assistant" kind="story" label="Assistant model" />
    <div class="assistant-actions" style="margin-top:12px">
      {#each actions as action (action)}
        <button class="button secondary small" onclick={() => toast('Assistant preview', `${action} is not implemented; ${selectedModelName('assistant')} is a prototype selection.`)}>{action}</button>
      {/each}
    </div>
    <div class="ai-input">
      <input placeholder="Ask RTI anything…" />
      <button class="icon-button" onclick={() => toast('Assistant preview', 'Prompt submission is not implemented.')}><Icon name="chevron" size={16} /></button>
    </div>
    <p style="font-size:9px;color:#747d95;margin-bottom:0">No prompt is sent and no local model is executed in this prototype.</p>
  </div>
  <div class="runner-mini">
    <div class="runner-mini-head"><strong>Runners</strong><span>See the Runners page for authenticated records</span></div>
    <div class="local-note"><Icon name="shield" size={15} /> The control plane accepts bounded metadata only. Asset transfer is not implemented.</div>
  </div>
</aside>
