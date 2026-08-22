<script lang="ts">
  import { onMount } from 'svelte';
  import { page } from '$app/state';

  interface Heading {
    id: string;
    text: string;
    level: number;
  }

  let headings = $state<Heading[]>([]);

  function generateId(text: string) {
    return text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '');
  }

  function parseHeadings() {
    const content = document.querySelector('.markdown-body');
    if (!content) return;
    
    const elements = content.querySelectorAll('h2, h3');
    const newHeadings: Heading[] = [];
    
    elements.forEach((el) => {
      if (!el.id) {
        el.id = generateId(el.textContent || '');
      }
      newHeadings.push({
        id: el.id,
        text: el.textContent || '',
        level: parseInt(el.tagName.charAt(1), 10)
      });
    });
    
    headings = newHeadings;
  }

  // Parse headings when the component mounts and whenever the route changes
  onMount(() => {
    parseHeadings();
  });

  $effect(() => {
    // Re-run whenever the path changes to parse the new markdown content
    const _path = page.url.pathname;
    setTimeout(parseHeadings, 0);
  });
</script>

{#if headings.length > 0}
  <div class="toc">
    <h3>On this page</h3>
    <ul>
      {#each headings as heading}
        <li class="level-{heading.level}">
          <a href="#{heading.id}">{heading.text}</a>
        </li>
      {/each}
    </ul>
  </div>
{/if}

<style>
  .toc {
    padding: 32px 20px;
    position: sticky;
    top: 0;
    max-height: 100vh;
    overflow-y: auto;
  }
  .toc h3 {
    margin: 0 0 12px;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #91a9ff;
  }
  .toc ul {
    list-style: none;
    padding: 0;
    margin: 0;
    display: grid;
    gap: 8px;
  }
  .toc a {
    display: block;
    color: #b8c1dc;
    text-decoration: none;
    font-size: 0.9rem;
    line-height: 1.4;
    transition: color 0.2s;
  }
  .toc a:hover {
    color: #fff;
  }
  .level-2 {
    margin-top: 4px;
  }
  .level-3 {
    padding-left: 12px;
    font-size: 0.85rem;
  }
  .level-3 a {
    color: #858ca5;
  }
</style>
