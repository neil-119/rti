<script lang="ts">
  import Sidebar from '$lib/components/Sidebar.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import sidebarConfig from '$lib/docs/sidebar.json';
  import { page } from '$app/state';
  import { resolve } from '$app/paths';

  let { children } = $props();
  let menuOpen = $state(false);

  function closeMenu(): void {
    menuOpen = false;
  }
</script>

<div class:menu-open={menuOpen}>
  <div class="app-shell">
    <Sidebar onClose={closeMenu} />
    <div
      class="sidebar-backdrop"
      role="button"
      tabindex="-1"
      aria-label="Close navigation"
      onclick={closeMenu}
      onkeydown={(e) => {
        if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          closeMenu();
        }
      }}
    ></div>
    <div class="main-column">
      <main class="docs-main">
        <div class="docs-container">
          <aside class="docs-sidebar">
            <nav>
              {#each sidebarConfig as category}
                <div class="category">
                  <h3>{category.category}</h3>
                  <ul>
                    {#each category.pages as item}
                      <li>
                        <a 
                          href={resolve(item.path)} 
                          class:active={page.url.pathname === resolve(item.path)}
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
          </div>
        </div>
        <Footer />
      </main>
    </div>
  </div>
</div>

<style>
  .app-shell {
    display: grid;
    grid-template-columns: 240px 1fr;
    min-height: 100vh;
    background: #0e1018;
    color: #f1f4ff;
  }
  .main-column {
    display: flex;
    flex-direction: column;
    overflow-x: hidden;
  }
  .docs-main {
    flex: 1;
    display: flex;
    flex-direction: column;
  }
  .docs-container {
    display: grid;
    grid-template-columns: 240px 1fr;
    flex: 1;
  }
  .docs-sidebar {
    padding: 32px 20px;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
    background: #131722;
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

  @media (max-width: 768px) {
    .app-shell {
      grid-template-columns: 1fr;
    }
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
