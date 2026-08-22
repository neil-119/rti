<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import AppShell from '$lib/components/AppShell.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import { createRtiApiClient, type Runner } from '$lib/api/rti';
  import { sessionState } from '$lib/auth/session.svelte';
  import { RtiWebRtcClient } from '$lib/webrtc';

  let runners = $state<Runner[]>([]);
  let loadingRunners = $state(true);
  let runnerError = $state('');
  
  let selectedRunner = $state<string>('');
  
  let webRtcClient = $state<RtiWebRtcClient | null>(null);
  let connecting = $state(false);
  let connectError = $state('');
  
  let assets = $state<any[]>([]);
  let loadingAssets = $state(false);
  
  let selectedAssetId = $state<string>('');
  let loadingAsset = $state(false);
  let assetUrl = $state<string>('');

  onMount(async () => {
    try {
      const api = createRtiApiClient();
      runners = await api.listRunners();
    } catch (err) {
      runnerError = err instanceof Error ? err.message : 'Failed to fetch runners';
    } finally {
      loadingRunners = false;
    }
  });

  onDestroy(() => {
    if (assetUrl) {
      URL.revokeObjectURL(assetUrl);
    }
    if (webRtcClient) {
      webRtcClient.close();
    }
  });

  async function connectToRunner() {
    if (!selectedRunner) return;
    
    if (webRtcClient) {
      webRtcClient.close();
      webRtcClient = null;
    }
    
    connecting = true;
    connectError = '';
    assets = [];
    assetUrl = '';
    selectedAssetId = '';
    
    try {
      const tenantId = sessionState.selectedTenantId;
      const userUid = sessionState.data?.uid;
      
      if (!tenantId || !userUid) {
        throw new Error('Not authenticated or no tenant selected');
      }
      
      const client = new RtiWebRtcClient(tenantId, userUid, selectedRunner);
      await client.connect();
      webRtcClient = client;
      
      loadingAssets = true;
      assets = await client.listAssets();
    } catch (err) {
      connectError = err instanceof Error ? err.message : 'Failed to connect';
      if (webRtcClient) {
        webRtcClient.close();
        webRtcClient = null;
      }
    } finally {
      connecting = false;
      loadingAssets = false;
    }
  }

  let streamProgress = $state('');
  let isLiveStreaming = $state(false);
  let isReady = $state(false);
  let videoElement = $state<HTMLVideoElement | null>(null);

  function formatBytes(bytes: number): string {
    if (!bytes || bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  }

  function loadAsset(id: string, totalExpectedBytes?: number) {
    selectedAssetId = id;
    isLiveStreaming = true;
    isReady = false;
    streamProgress = totalExpectedBytes ? formatBytes(totalExpectedBytes) : '';
    
    // Direct range-request live stream from runner: 0 JS memory overhead, instant start & seeking
    assetUrl = `http://127.0.0.1:13338/assets/${encodeURIComponent(id)}`;
    
    if (videoElement) {
      videoElement.load();
      videoElement.play().catch(() => {});
    }
  }

  function handleVideoReady() {
    isLiveStreaming = false;
    isReady = true;
  }
</script>

<svelte:head><title>Assets · RTI Studio</title></svelte:head>

<AppShell>
  <p class="eyebrow">ASSETS</p>
  <h1>Asset Browser</h1>
  <p class="intro">Connect to a runner to view and play available assets directly via WebRTC.</p>
  
  <section class="card">
    <h2>Runners</h2>
    {#if loadingRunners}
      <p>Loading runners...</p>
    {:else if runnerError}
      <p style="color: #ff6b6b">{runnerError}</p>
    {:else if runners.length === 0}
      <p>No active runners found.</p>
    {:else}
      <div class="runner-selector">
        <select bind:value={selectedRunner}>
          <option value="">-- Select a Runner --</option>
          {#each runners as runner}
            <option value={runner.id}>{runner.name || runner.id}</option>
          {/each}
        </select>
        <button class="button" onclick={connectToRunner} disabled={!selectedRunner || connecting}>
          {connecting ? 'Connecting...' : 'Connect'}
        </button>
      </div>
      {#if connectError}
        <p style="color: #ff6b6b">{connectError}</p>
      {/if}
    {/if}
  </section>
  
  {#if webRtcClient && !connecting}
    <section class="card">
      <h2>Available Assets</h2>
      {#if loadingAssets}
        <p>Loading assets...</p>
      {:else if assets.length === 0}
        <p>No assets found.</p>
      {:else}
        <ul class="asset-list">
          {#each assets as asset}
            <li>
              <button 
                class="asset-btn" 
                onclick={() => loadAsset(asset.id || asset, asset.byte_length)} 
                disabled={loadingAsset && selectedAssetId === (asset.id || asset)}>
                <strong>{asset.name || asset.id || asset}</strong>
                {#if asset.byte_length}
                  <span style="color: #91a9ff; margin-left: 10px; font-size: 0.9em;">({formatBytes(asset.byte_length)})</span>
                {/if}
              </button>
            </li>
          {/each}
        </ul>
      {/if}
    </section>
  {/if}
  
  {#if selectedAssetId}
    <section class="card">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
        <div>
          <h2 style="margin: 0 0 4px 0;">Preview: {selectedAssetId}</h2>
          {#if streamProgress}
            <span style="color: #91a9ff; font-size: 0.85rem;">File Size: {streamProgress}</span>
          {/if}
        </div>
        {#if isLiveStreaming}
          <span style="background: #dc2626; color: white; padding: 4px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: bold;">
            🔴 LIVE STREAMING
          </span>
        {:else if isReady}
          <span style="background: #16a34a; color: white; padding: 4px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: bold;">
            🟢 LIVE STREAM READY
          </span>
        {/if}
      </div>

      <!-- Live Video Player -->
      <div style="position: relative; background: #000; border-radius: 10px; overflow: hidden; max-width: 800px; box-shadow: 0 10px 35px rgba(0,0,0,0.6);">
        <!-- svelte-ignore a11y_media_has_caption -->
        <video 
          bind:this={videoElement}
          src={assetUrl} 
          controls 
          autoplay 
          playsinline
          onloadeddata={handleVideoReady}
          onplaying={handleVideoReady}
          style="width: 100%; max-height: 500px; display: block;">
        </video>
      </div>
    </section>
  {/if}

  <Footer />
</AppShell>

<style>
  .eyebrow { color: #91a9ff; font-size: .75rem; letter-spacing: .16em; }
  h1 { margin: 8px 0; font-size: clamp(2rem, 5vw, 3.5rem); }
  p { color: #bac5df; line-height: 1.6; }
  .card { margin-top: 28px; padding: 24px; border: 1px solid #2b3045; border-radius: 14px; background: #151a29; }
  .runner-selector { display: flex; gap: 10px; align-items: center; }
  select { padding: 10px; border-radius: 8px; background: #222736; border: 1px solid #3d455d; color: #dce5ff; min-width: 200px; }
  .button { display: inline-block; padding: 10px 14px; border-radius: 8px; background: #3853a6; border: none; color: #dce5ff; cursor: pointer; }
  .button:disabled { opacity: 0.5; cursor: not-allowed; }
  .asset-list { list-style: none; padding: 0; display: flex; flex-direction: column; gap: 8px; }
  .asset-btn { padding: 10px; background: #222736; border: 1px solid #3d455d; color: #dce5ff; border-radius: 6px; cursor: pointer; text-align: left; }
  .asset-btn:hover:not(:disabled) { background: #3853a6; }
  .asset-btn:disabled { opacity: 0.5; }
</style>
