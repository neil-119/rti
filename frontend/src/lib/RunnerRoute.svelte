<script lang="ts">
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import AppShell from '$lib/components/AppShell.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import { createRtiApiClient, type Runner } from './api/rti';

  let runners = $state<Runner[]>([]);
  let loading = $state(true);
  let error = $state('');

  onMount(async () => {
    try {
      const api = createRtiApiClient();
      runners = await api.listRunners();
    } catch (err) {
      error = err instanceof Error ? err.message : 'Failed to fetch runners';
    } finally {
      loading = false;
    }
  });
</script>

<AppShell>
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
        {#each runners as runner (runner.id)}
          <div class="runner-item" style="margin-top: 10px; padding: 10px; background: rgba(255,255,255,0.05); border-radius: 6px;">
            <span><strong>{runner.name || runner.id || 'Unnamed Runner'}</strong></span>
            <span>Status: {runner.status || 'Connected'}</span>
          </div>
        {/each}
      {/if}
      <a class="button" href={resolve('/docs/runners')}>Runner setup</a>
    </section>
    
    <section class="downloads">
      <h2>Model downloads</h2>
      <p>Placeholder links only. No model download is implemented and no model bytes are sent through the RTI cloud control plane.</p>
      <div class="download-list">
        <button type="button" class="disabled-link" disabled>Desktop Runner (Windows) - Coming soon</button>
        <button type="button" class="disabled-link" disabled>Desktop Runner (Mac) - Coming soon</button>
      </div>
    </section>
  <Footer />
</AppShell>

<style>
  .eyebrow { color: #91a9ff; font-size: .75rem; letter-spacing: .16em; } h1 { margin: 8px 0; font-size: clamp(2rem, 5vw, 3.5rem); } p { color: #bac5df; line-height: 1.6; } .runner-card, .downloads { margin-top: 28px; padding: 24px; border: 1px solid #2b3045; border-radius: 14px; background: #151a29; } .runner-card div { display: flex; justify-content: space-between; gap: 12px; } .runner-card span { color: #e7b875; } .button, .disabled-link { color: #dce5ff; } .button { display: inline-block; margin-top: 8px; padding: 10px 14px; border-radius: 8px; background: #3853a6; text-decoration: none; } .download-list { display: grid; gap: 10px; } .disabled-link { text-align: left; border: 0; padding: 0; background: transparent; font: inherit; opacity: .6; }
</style>
