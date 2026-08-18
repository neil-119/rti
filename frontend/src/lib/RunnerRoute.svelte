<script lang="ts">
  import { onMount } from 'svelte';
  import Footer from '$lib/components/Footer.svelte';
  import { RtiApiClient } from './api/rti';

  const nav = [
    ['Home', '/'],
    ['Projects', '/projects'],
    ['Assets', '/assets'],
    ['Runners', '/runners'],
    ['Settings', '/settings'],
    ['Help', '/help'],
  ];

  let runners: any[] = [];
  let loading = true;
  let error = '';

  onMount(async () => {
    try {
      const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
      runners = await api.listRunners();
    } catch (err: any) {
      error = err.message || 'Failed to fetch runners';
    } finally {
      loading = false;
    }
  });
</script>

<div class="route-shell">
  <aside>
    <a class="brand" href="/">RTI</a>
    <nav>{#each nav as [label, href] (href)}<a {href} aria-current={label === 'Runners' ? 'page' : undefined}>{label}</a>{/each}</nav>
  </aside>
  <main>
    <p class="eyebrow">CONTROL PLANE</p>
    <h1>Runners</h1>
    <p class="intro">Runners receive queued take metadata and acknowledge receipt. Generation stays disabled until the runner capability contract is implemented.</p>
    
    <section class="runner-card">
      <div><strong>Desktop runner</strong><span>{loading ? 'Checking status...' : (runners.length > 0 ? 'Active' : 'No runners available')}</span></div>
      {#if loading}
        <p>Loading runners...</p>
      {:else if error}
        <p style="color: #ff6b6b">{error}</p>
      {:else if runners.length === 0}
        <p>No active runners found. Please set up a runner to start processing jobs.</p>
      {:else}
        {#each runners as runner}
          <div class="runner-item" style="margin-top: 10px; padding: 10px; background: rgba(255,255,255,0.05); border-radius: 6px;">
            <span><strong>{runner.name || runner.id || 'Unnamed Runner'}</strong></span>
            <span>Status: {runner.status || 'Connected'}</span>
          </div>
        {/each}
      {/if}
      <a class="button" href="/help">Runner setup</a>
    </section>
    
    <section class="downloads">
      <h2>Model downloads</h2>
      <p>Placeholder links only. No model download is implemented and no model bytes are sent through the RTI cloud control plane.</p>
      <div class="download-list">
        <a href="#" class="disabled-link" title="Coming soon">Desktop Runner (Windows) - Coming soon</a>
        <a href="#" class="disabled-link" title="Coming soon">Desktop Runner (Mac) - Coming soon</a>
      </div>
    </section>
    <Footer />
  </main>
</div>

<style>
  .route-shell { min-height: 100vh; display: grid; grid-template-columns: 220px 1fr; background: #0e1018; color: #f1f4ff; }
  aside { padding: 28px 20px; border-right: 1px solid #2b3045; background: #131722; }
  .brand { display: block; margin-bottom: 32px; color: #fff; font-size: 1.5rem; font-weight: 800; text-decoration: none; }
  nav { display: grid; gap: 5px; } nav a { padding: 10px 12px; border-radius: 8px; color: #b8c1dc; text-decoration: none; } nav a[aria-current='page'], nav a:hover { background: #252d45; color: #fff; }
  main { max-width: 900px; padding: 64px; } .eyebrow { color: #91a9ff; font-size: .75rem; letter-spacing: .16em; } h1 { margin: 8px 0; font-size: clamp(2rem, 5vw, 3.5rem); } p { color: #bac5df; line-height: 1.6; } .runner-card, .downloads { margin-top: 28px; padding: 24px; border: 1px solid #2b3045; border-radius: 14px; background: #151a29; } .runner-card div { display: flex; justify-content: space-between; gap: 12px; } .runner-card span { color: #e7b875; } .button, .download-list a { color: #dce5ff; } .button { display: inline-block; margin-top: 8px; padding: 10px 14px; border-radius: 8px; background: #3853a6; text-decoration: none; } .download-list { display: grid; gap: 10px; }
  @media (max-width: 700px) { .route-shell { grid-template-columns: 1fr; } aside { border-right: 0; border-bottom: 1px solid #2b3045; } nav { grid-template-columns: repeat(3, 1fr); } main { padding: 36px 24px; } }
</style>
