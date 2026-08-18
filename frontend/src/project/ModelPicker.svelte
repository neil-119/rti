<script lang="ts">
  import { modelCatalog } from './data.js';
  import { state, setModel } from './state.svelte.ts';
  import type { ModelKind } from './types.js';

  interface Props {
    id: string;
    kind: ModelKind;
    label?: string;
  }
  let { id, kind, label = 'Model' }: Props = $props();

  const choices = $derived(modelCatalog[kind] ?? modelCatalog.story);
  const currentValue = $derived(state.modelState[id] || choices[0].modelId);
  const selectedModel = $derived(choices.find(c => c.modelId === currentValue) || choices[0]);
</script>

<div class="model-control">
  <span class="model-label">{label}</span>
  <select class="model-select" value={currentValue} onchange={(e) => setModel(id, (e.currentTarget as HTMLSelectElement).value)}>
    {#each choices as choice (choice.modelId)}
      <option value={choice.modelId} disabled={choice.readinessState === 'unsupported'}>{choice.displayName}</option>
    {/each}
  </select>

  <div class="model-readiness">
    {#if selectedModel.readinessState === 'installed'}
      <span class="status-installed">Prototype state: available</span>
    {:else if selectedModel.readinessState === 'not-installed'}
      <span class="status-not-installed">Prototype state: not installed</span>
      <button disabled class="download-btn" title="Future feature">Download (Unavailable)</button>
    {:else if selectedModel.readinessState === 'unsupported'}
      <span class="status-unsupported">Prototype state: unsupported</span>
    {:else if selectedModel.readinessState === 'future-download'}
      <span class="status-future">Prototype state: future download</span>
      <button disabled class="download-btn" title="Future feature">Download (Future Feature)</button>
    {/if}
  </div>
</div>

<style>
  .model-readiness {
    font-size: 0.85em;
    margin-top: 4px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .download-btn {
    font-size: 0.85em;
    padding: 2px 6px;
    cursor: not-allowed;
    opacity: 0.6;
  }
  .status-installed { color: var(--color-success, #4caf50); }
  .status-not-installed { color: var(--color-warning, #ff9800); }
  .status-unsupported { color: var(--color-error, #f44336); }
  .status-future { color: var(--color-info, #2196f3); }
</style>
