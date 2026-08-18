<script lang="ts">
  import '../../dashboard/dashboard.css';
  import Sidebar from './Sidebar.svelte';
  import Topbar from './Topbar.svelte';

  let { children, scroll = true, padded = true } = $props<{
    children: import('svelte').Snippet;
    scroll?: boolean;
    padded?: boolean;
  }>();

  let menuOpen = $state(false);

  function openMenu() {
    menuOpen = true;
  }
</script>

<div class="app-shell" class:menu-open={menuOpen}>
  <Sidebar isOpen={menuOpen} onClose={() => menuOpen = false} />
  
  <div
    class="sidebar-backdrop"
    role="button"
    tabindex="-1"
    aria-label="Close navigation"
    onclick={() => menuOpen = false}
    onkeydown={(e) => {
      if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        menuOpen = false;
      }
    }}
  ></div>

  <div class="main-column">
    <Topbar onOpenMenu={openMenu} />
    {#if scroll}
      <main class="{padded ? 'dashboard-main' : ''} scroll-view">
        {@render children()}
      </main>
    {:else}
      <main class="{padded ? 'dashboard-main' : ''}">
        {@render children()}
      </main>
    {/if}
  </div>
</div>
