<script lang="ts">
  import '../../dashboard/dashboard.css';
  import Sidebar from './Sidebar.svelte';
  import Topbar from './Topbar.svelte';

  let { children, scroll = true } = $props<{
    children: import('svelte').Snippet;
    scroll?: boolean;
  }>();

  let menuOpen = $state(false);

  function openMenu() {
    menuOpen = true;
  }
</script>

<div class="shell" class:menu-open={menuOpen}>
  <Sidebar isOpen={menuOpen} onClose={() => menuOpen = false} />
  <div class="content">
    <Topbar onOpenMenu={openMenu} />
    {#if scroll}
      <main class="main scroll-view">
        {@render children()}
      </main>
    {:else}
      <main class="main">
        {@render children()}
      </main>
    {/if}
  </div>
</div>
