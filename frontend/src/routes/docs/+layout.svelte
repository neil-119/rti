<script lang="ts">
  import AppShell from '$lib/components/AppShell.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import TableOfContents from './TableOfContents.svelte';
  import sidebarConfig from '$lib/docs/sidebar.json';
  import { page } from '$app/state';
  import { resolve } from '$app/paths';

  let { children } = $props();

  function docsPath(path: string): '/docs' | '/docs/models' | '/docs/runners' | '/docs/roles' {
    if (path === '/docs/models' || path === '/docs/runners' || path === '/docs/roles') return path;
    return '/docs';
  }
</script>

<AppShell scroll={false} padded={false}>
  <div class="docs-container">
    <aside class="docs-sidebar">
      <nav>
        {#each sidebarConfig as category (category.category)}
                <div class="category">
                  <h3>{category.category}</h3>
                  <ul>
                    {#each category.pages as item (item.path)}
                      <li>
                        <a 
                          href={resolve(docsPath(item.path))}
                          class:active={page.url.pathname === resolve(docsPath(item.path))}
                        >
                          {item.title}
                        </a>
                      </li>
                    {/each}
                  </ul>
                </div>
              {/each}
            </nav>
          </aside>
    <div class="docs-content markdown-body">
      {@render children()}
      <Footer />
    </div>
    <aside class="docs-right-sidebar">
      <TableOfContents />
    </aside>
  </div>
</AppShell>

<style>
  .docs-container {
    display: grid;
    grid-template-columns: 240px minmax(0, 1fr) 240px;
    min-height: calc(100vh - 68px);
  }
  .docs-sidebar {
    padding: 32px 20px;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
    background: #131722;
    overflow-y: auto;
  }
  .docs-sidebar h3 {
    margin: 0 0 12px;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #91a9ff;
  }
  .docs-sidebar ul {
    list-style: none;
    padding: 0;
    margin: 0 0 24px;
    display: grid;
    gap: 4px;
  }
  .docs-sidebar a {
    display: block;
    padding: 8px 12px;
    color: #b8c1dc;
    text-decoration: none;
    border-radius: 6px;
    font-size: 0.95rem;
    transition: background 0.2s, color 0.2s;
  }
  .docs-sidebar a:hover {
    background: rgba(255, 255, 255, 0.05);
    color: #fff;
  }
  .docs-sidebar a.active {
    background: rgba(143, 77, 255, 0.15);
    color: #a978ff;
    font-weight: 500;
  }
  .docs-content {
    padding: 48px;
    max-width: 800px;
  }
  
  /* Markdown Styles */
  :global(.markdown-body h1) {
    margin-top: 0;
    font-size: 2.5rem;
    margin-bottom: 24px;
  }
  :global(.markdown-body h2) {
    margin-top: 32px;
    font-size: 1.75rem;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(255,255,255,0.1);
  }
  :global(.markdown-body p) {
    line-height: 1.6;
    margin-bottom: 16px;
    color: #bac5df;
  }
  :global(.markdown-body code) {
    background: rgba(255,255,255,0.1);
    padding: 2px 6px;
    border-radius: 4px;
    font-family: monospace;
    font-size: 0.9em;
  }

  .docs-right-sidebar {
    border-left: 1px solid rgba(255, 255, 255, 0.08);
    background: #131722;
  }

  @media (max-width: 1024px) {
    .docs-container {
      grid-template-columns: 240px minmax(0, 1fr);
    }
    .docs-right-sidebar {
      display: none;
    }
  }

  @media (max-width: 768px) {
    .docs-container {
      grid-template-columns: 1fr;
    }
    .docs-sidebar {
      border-right: none;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .docs-content {
      padding: 24px;
    }
  }
</style>
