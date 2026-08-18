<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';

  interface ContextItem {
    icon: string;
    strong: string;
    p: string;
  }

  interface Props {
    title: string;
    intro: string;
    items: ContextItem[];
    linkLabel?: string;
    onLink?: () => void;
  }
  let { title, intro, items, linkLabel = '', onLink = () => {} }: Props = $props();
</script>

<aside class="panel context-panel" aria-labelledby="context-title">
  <h3 id="context-title">{title}</h3>
  <p class="context-intro">{intro}</p>
  <div class="context-list">
    {#each items as item}
      <div class="context-item">
        <span class="context-item-icon"><Icon name={item.icon} size={17} /></span>
        <div><strong>{item.strong}</strong><p>{item.p}</p></div>
      </div>
    {/each}
  </div>
  {#if linkLabel}
    <button class="context-link" type="button" onclick={onLink}>
      {linkLabel} <Icon name="arrow" size={13} />
    </button>
  {/if}
</aside>
