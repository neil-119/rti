<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { onMount } from 'svelte';
  import { createRtiApiClient, type Runner } from '$lib/api/rti';

  interface Props {
    view: string;
  }
  let { view }: Props = $props();

  let runners = $state<Runner[]>([]);
  let loaded = $state(false);

  onMount(async () => {
    try {
      const api = createRtiApiClient();
      runners = await api.listRunners();
    } catch {
      runners = [];
    } finally {
      loaded = true;
    }
  });

  const now = $state(Date.now());
  const onlineRunners = $derived(
    runners.filter((r) => {
      const lastSeen = r.last_seen_at ? new Date(r.last_seen_at).getTime() : 0;
      return (now - lastSeen) < 60_000;
    })
  );

  const hasRunners = $derived(runners.length > 0);
  const onlineCount = $derived(onlineRunners.length);
</script>

<section class="panel compact-panel runner-panel" aria-labelledby="runner-heading">
  <div class="compact-heading">
    <div><span class="section-kicker">Local compute</span><h2 id="runner-heading">Runners</h2></div>
    {#if hasRunners}
      <a class="link-button" href="/runners">
        Manage <Icon name="arrow" size={14} />
      </a>
    {/if}
  </div>
  {#if !hasRunners}
    <div class="runner-empty">
      <div class="runner-empty-copy">
        <strong>No runners connected</strong>
        <p>Install RTI Runner on a computer to start creating locally.</p>
        <a class="button button-secondary button-small" href="/runners">
          <Icon name="download" size={17} /><span>Install Runner</span>
        </a>
      </div>
      <div class="runner-device-illustration" aria-hidden="true"><Icon name="monitor" size={48} /><span><Icon name="plus" size={19} /></span></div>
    </div>
  {:else}
    <div class="runner-summary">
      <div class="runner-count {onlineCount === 0 ? 'offline-count' : ''}">
        <span class="online-orb {onlineCount === 0 ? 'offline' : ''}"></span>
        <div>
          <strong>
            {#if onlineCount === 0}
              0 / {runners.length} runners online
            {:else}
              {onlineCount} {onlineCount === 1 ? 'runner' : 'runners'} online
            {/if}
          </strong>
          <span>
            {#if onlineCount === 0}
              All runners are currently offline
            {:else if onlineCount === runners.length}
              {onlineCount === 1 ? 'Ready for work' : 'Both are ready for work'}
            {:else}
              {onlineCount} of {runners.length} ready for work
            {/if}
          </span>
        </div>
      </div>
      <div class="runner-list">
        {#each runners as r (r.id)}
          {@const isOnline = (now - (r.last_seen_at ? new Date(r.last_seen_at).getTime() : 0)) < 60_000}
          <div class="runner-row">
            <span class="runner-symbol"><Icon name="cpu" size={18} /></span>
            <div>
              <strong>{r.name || 'Runner'}</strong>
              <span>{isOnline ? 'Active' : 'Offline'}</span>
            </div>
            <span class="runner-status {isOnline ? '' : 'offline-status'}">{isOnline ? 'Ready' : 'Offline'}</span>
          </div>
        {/each}
      </div>
    </div>
  {/if}
</section>

<style>
  .online-orb.offline {
    background: #64748b;
    box-shadow: 0 0 0 5px rgba(100, 116, 139, 0.12);
  }
  .runner-status.offline-status {
    color: #94a3b8;
  }
  .runner-count.offline-count {
    border: 1px solid rgba(148, 163, 184, 0.14);
    background: linear-gradient(90deg, rgba(148, 163, 184, 0.08), rgba(148, 163, 184, 0.015));
  }
</style>
