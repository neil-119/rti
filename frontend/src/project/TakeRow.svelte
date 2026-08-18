<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import type { Take } from '../lib/api/rti';
  import { state, selectTake, prototype } from './state.svelte.ts';
  import { showProjectToast } from './toasts.svelte.ts';

  interface Props {
    take: Take;
  }
  let { take }: Props = $props();

  const selected = $derived(state.selectedTake === take.id);
  const promoted = $derived(state.promotedTake === take.id);
  const statusClass = $derived(
    take.status === 'Ready' ? 'ready' : take.status === 'Queued' ? 'queued' : 'pending',
  );
</script>

<div
  class="take-row {selected ? 'selected' : ''} {promoted ? 'promoted' : ''}"
  role="button"
  tabindex="0"
  onclick={() => selectTake(take.id)}
  onkeydown={(e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      selectTake(take.id);
    }
  }}
>
  <div class="take-thumb" style="background-image:url('{take.image}');background-position:{take.pos}"></div>
  <div class="take-copy">
    <h3>Take {take.take_number || take.id} · {take.name || 'Untitled'}{#if promoted}<span class="promoted-badge">PROMOTED</span>{/if}</h3>
    <p>{take.description || take.id}</p>
    <div class="take-meta"><span>{take.duration || '0:00'}</span><span>{take.res || '1080p'}</span><span>{take.created_at ? new Date(take.created_at).toLocaleTimeString() : ''}</span></div>
  </div>
  <div class="take-actions">
    <span class="status {statusClass}">{take.status}</span>
    {#if take.status === 'Ready'}
      <button class="icon-button" onclick={(e) => {
        e.stopPropagation();
        showProjectToast(`Take ${take.id}`, 'Preview playback would open here.');
      }}><Icon name="play" size={15} /></button>
    {/if}
    <button class="icon-button" onclick={(e) => {
      e.stopPropagation();
      prototype();
    }}><Icon name="dots" size={14} /></button>
  </div>
</div>
