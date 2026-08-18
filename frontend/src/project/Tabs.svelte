<script lang="ts">
  import { state, setState, prototype } from './state.svelte.ts';

  interface Props {
    active: string;
  }
  let { active }: Props = $props();

  const items = ['Overview', 'Seasons', 'Episodes', 'Scenes', 'Takes', 'Assets'];

  function onTab(tab: string): void {
    if (tab === 'seasons') setState(state.currentState === 'empty' ? 'empty' : 'season');
    else if (tab === 'episodes') setState(state.currentState === 'season' ? 'season' : 'pending');
    else if (tab === 'scenes' || tab === 'takes') setState('takes');
    else prototype();
  }
</script>

<div class="tabs">
  {#each items as item}
    <button class="tab {item.toLowerCase() === active ? 'active' : ''}" type="button" onclick={() => onTab(item.toLowerCase())}>
      {item}
    </button>
  {/each}
</div>
