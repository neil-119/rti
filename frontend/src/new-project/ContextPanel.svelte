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
    linkHref?: string;
    onLink?: () => void;
  }
  let { title, intro, items, linkLabel = '', linkHref = '', onLink = () => {} }: Props = $props();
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
    {#if linkHref}
      <a class="context-link" href={linkHref} target="_blank" rel="noopener noreferrer" style="text-decoration: none;">
        {linkLabel} <Icon name="arrow" size={13} />
      </a>
    {:else}
      <button class="context-link" type="button" onclick={onLink}>
        {linkLabel} <Icon name="arrow" size={13} />
      </button>
    {/if}
  {/if}
</aside>
