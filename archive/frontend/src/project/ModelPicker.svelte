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
      <option value={choice.modelId} disabled={choice.readinessState === 'unsupported'}>
        {choice.displayName}
      </option>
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
    {#if selectedModel.runtimeRequirements}
      <span class="runtime-tag">{selectedModel.runtimeRequirements}</span>
    {/if}
  </div>

  {#if selectedModel.subtitle}
    <div class="model-subtitle-box" class:is-prototyping={selectedModel.tier === 'prototyping'}>
      {#if selectedModel.tier === 'prototyping'}
        <span class="tier-pill pill-prototyping">Prototyping</span>
      {:else if selectedModel.tier === 'production'}
        <span class="tier-pill pill-production">Studio Quality</span>
      {:else if selectedModel.tier === 'auto'}
        <span class="tier-pill pill-auto">Auto-Select</span>
      {/if}
      <span class="subtitle-text">{selectedModel.subtitle}</span>
    </div>
  {/if}
</div>

<style>
  .model-readiness {
    font-size: 0.82em;
    margin-top: 4px;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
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
  .runtime-tag {
    color: #94a3b8;
    font-size: 0.85em;
    background: rgba(255, 255, 255, 0.05);
    padding: 1px 6px;
    border-radius: 3px;
  }
  .model-subtitle-box {
    margin-top: 6px;
    padding: 5px 8px;
    border-radius: 4px;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.08);
    display: flex;
    align-items: baseline;
    gap: 6px;
    font-size: 0.78rem;
    line-height: 1.35;
    color: #cbd5e1;
  }
  .model-subtitle-box.is-prototyping {
    border-left: 3px solid #f59e0b;
    background: rgba(245, 158, 11, 0.06);
  }
  .tier-pill {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    padding: 1px 5px;
    border-radius: 3px;
    flex-shrink: 0;
  }
  .pill-prototyping {
    background: rgba(245, 158, 11, 0.2);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.4);
  }
  .pill-production {
    background: rgba(16, 185, 129, 0.2);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.4);
  }
  .pill-auto {
    background: rgba(99, 102, 241, 0.2);
    color: #a5b4fc;
    border: 1px solid rgba(99, 102, 241, 0.4);
  }
  .subtitle-text {
    flex: 1;
  }
</style>
