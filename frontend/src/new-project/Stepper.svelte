<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { stepMeta } from './data.js';
  import { state, setStep } from './state.svelte.ts';

  const currentIndex = $derived(stepMeta.findIndex((step) => step.id === state.step));

  function labelFor(stepId: string): string {
    return stepMeta.find((step) => step.id === stepId)?.label ?? '';
  }
</script>

<nav class="stepper" aria-label="Project creation steps">
  {#each stepMeta as step, index}
    {@const complete = state.step === 'success' || index < currentIndex}
    {@const active = step.id === state.step}
    {@const canVisit = complete || active || index <= state.maxReached}
    {@const stepClass = [
      'step-button',
      complete ? 'is-complete' : '',
      active ? 'is-active' : '',
      canVisit ? 'can-visit' : '',
    ]
      .filter(Boolean)
      .join(' ')}
    <button
      class={stepClass}
      type="button"
      onclick={() => canVisit && setStep(step.id)}
      disabled={!canVisit}
      aria-current={active ? 'step' : 'false'}
    >
      <span class="step-index">
        {#if complete}
          <Icon name="check" size={15} />
        {:else}
          {index + 1}
        {/if}
      </span>
      <span class="step-copy"><strong>{step.label}</strong><span>{step.detail}</span></span>
    </button>
  {/each}
</nav>
