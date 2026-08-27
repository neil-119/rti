<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import AppShell from '$lib/components/AppShell.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import {
    createRtiApiClient,
    type Runner,
    type RunnerStats,
    type Project,
    type Season,
    type Episode,
    type Scene,
    type Take,
  } from '$lib/api/rti';
  import { sessionState } from '$lib/auth/session.svelte';
  import { RtiWebRtcClient } from '$lib/webrtc';

  // --- Types for Lazy Loaded Tree ---
  type NodeType =
    | 'runner'
    | 'enclave_root'
    | 'enclave_asset'
    | 'projects_root'
    | 'project'
    | 'season'
    | 'episode'
    | 'scene'
    | 'take';

  interface TreeNode {
    id: string;
    type: NodeType;
    label: string;
    sublabel?: string;
    badge?: string;
    badgeType?: 'active' | 'idle' | 'info' | 'success' | 'warn';
    expanded: boolean;
    loading: boolean;
    loaded: boolean;
    children: TreeNode[];
    data?: any;
    parentId?: string;
    runnerId?: string;
  }

  // --- State ---
  let tree = $state<TreeNode[]>([]);
  let loadingTree = $state(true);
  let globalError = $state('');
  let selectedNode = $state<TreeNode | null>(null);

  // WebRTC Client cache per runner
  let runnerClients = new Map<string, RtiWebRtcClient>();
  let runnerAssetsMap = $state<Record<string, any[]>>({});
  let runnersList = $state<Runner[]>([]);

  // Video Streaming State
  let assetUrl = $state<string>('');
  let selectedAssetId = $state<string>('');
  let streamFileSize = $state<string>('');
  let isLiveStreaming = $state(false);
  let isReady = $state(false);
  let videoElement = $state<HTMLVideoElement | null>(null);

  const api = createRtiApiClient();

  onMount(async () => {
    await loadRunnersTree();
  });

  onDestroy(() => {
    for (const client of runnerClients.values()) {
      client.close();
    }
    runnerClients.clear();
  });

  function formatBytes(bytes: number): string {
    if (!bytes || bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  }

  // --- Initial Tree Loading ---
  async function loadRunnersTree() {
    loadingTree = true;
    globalError = '';
    try {
      const runners = await api.listRunners();
      runnersList = runners;
      const nodes: TreeNode[] = [];

      for (const r of runners) {
        // Fetch stats for each runner asynchronously
        let stats: RunnerStats | null = null;
        try {
          stats = await api.getRunnerStats(r.id);
        } catch {
          // stats optional
        }

        const runnerNode: TreeNode = {
          id: `runner-${r.id}`,
          type: 'runner',
          label: r.name || `Runner ${r.id.slice(0, 8)}`,
          sublabel: r.id,
          badge: r.status === 'active' ? 'Active' : 'Idle',
          badgeType: r.status === 'active' ? 'active' : 'idle',
          expanded: false,
          loading: false,
          loaded: false,
          children: [],
          data: { runner: r, stats },
          runnerId: r.id,
        };

        nodes.push(runnerNode);
      }

      tree = nodes;
      if (tree.length > 0 && !selectedNode) {
        // Select first runner by default
        selectNode(tree[0]);
        // Auto-expand the first runner
        await toggleNode(tree[0]);
      }
    } catch (err) {
      globalError = err instanceof Error ? err.message : 'Failed to load runners';
    } finally {
      loadingTree = false;
    }
  }

  // --- Connect WebRTC and Fetch Enclave Assets ---
  async function getRunnerEnclaveAssets(runnerId: string): Promise<any[]> {
    if (runnerAssetsMap[runnerId]) {
      return runnerAssetsMap[runnerId];
    }

    const tenantId = sessionState.selectedTenantId;
    const userUid = sessionState.data?.uid;
    if (!tenantId || !userUid) return [];

    let client = runnerClients.get(runnerId);
    if (!client) {
      client = new RtiWebRtcClient(tenantId, userUid, runnerId);
      runnerClients.set(runnerId, client);
      try {
        await client.connect();
      } catch (e) {
        console.warn(`WebRTC connect to runner ${runnerId} failed:`, e);
      }
    }

    try {
      const assets = await client.listAssets();
      runnerAssetsMap[runnerId] = assets;
      return assets;
    } catch (e) {
      console.warn(`Failed to list assets for runner ${runnerId}:`, e);
      return [];
    }
  }

  // --- Lazy Loading Toggle Handler ---
  async function toggleNode(node: TreeNode, e?: Event) {
    if (e) e.stopPropagation();

    if (node.expanded) {
      node.expanded = false;
      return;
    }

    if (!node.loaded) {
      node.loading = true;
      try {
        await loadChildrenForNode(node);
        node.loaded = true;
      } catch (err) {
        console.error(`Failed to load children for ${node.type} (${node.id}):`, err);
      } finally {
        node.loading = false;
      }
    }

    node.expanded = true;
  }

  async function loadChildrenForNode(node: TreeNode) {
    switch (node.type) {
      case 'runner': {
        const runnerId = node.runnerId || node.data?.runner?.id;
        
        // 1. Direct Enclave Assets Group
        const enclaveRoot: TreeNode = {
          id: `enclave-root-${runnerId}`,
          type: 'enclave_root',
          label: 'Local Enclave Assets',
          sublabel: 'Files stored on runner',
          badge: 'Enclave',
          badgeType: 'info',
          expanded: false,
          loading: false,
          loaded: false,
          children: [],
          runnerId,
          parentId: node.id,
        };

        // 2. Workspace Projects Group
        const projectsRoot: TreeNode = {
          id: `projects-root-${runnerId}`,
          type: 'projects_root',
          label: 'Workspace Projects',
          sublabel: 'Seasons & Takes hierarchy',
          badge: 'Hierarchy',
          badgeType: 'info',
          expanded: false,
          loading: false,
          loaded: false,
          children: [],
          runnerId,
          parentId: node.id,
        };

        node.children = [enclaveRoot, projectsRoot];
        
        // Auto-fetch enclave asset count in background to update badge
        getRunnerEnclaveAssets(runnerId).then((assets) => {
          if (assets && assets.length > 0) {
            enclaveRoot.badge = `${assets.length} assets`;
            if (node.data?.stats) {
              node.data.stats.enclave_assets_count = assets.length;
            }
          }
        });
        break;
      }

      case 'enclave_root': {
        const runnerId = node.runnerId!;
        const assets = await getRunnerEnclaveAssets(runnerId);
        node.badge = `${assets.length} assets`;

        node.children = assets.map((a: any) => ({
          id: `asset-${runnerId}-${a.id || a.name || a}`,
          type: 'enclave_asset',
          label: a.name || a.id || a,
          sublabel: a.byte_length ? formatBytes(a.byte_length) : undefined,
          badge: a.byte_length ? formatBytes(a.byte_length) : 'File',
          badgeType: 'success',
          expanded: false,
          loading: false,
          loaded: true,
          children: [],
          data: a,
          runnerId,
          parentId: node.id,
        }));
        break;
      }

      case 'projects_root': {
        const projects = await api.listProjects();
        node.badge = `${projects.length} projects`;

        node.children = projects.map((p: Project) => ({
          id: `project-${p.id}`,
          type: 'project',
          label: p.name || `Project ${p.id.slice(0, 8)}`,
          sublabel: p.description || undefined,
          badge: 'Project',
          badgeType: 'info',
          expanded: false,
          loading: false,
          loaded: false,
          children: [],
          data: p,
          runnerId: node.runnerId,
          parentId: node.id,
        }));
        break;
      }

      case 'project': {
        const seasons = await api.listSeasons(node.data.id);
        node.badge = `${seasons.length} seasons`;

        node.children = seasons.map((s: Season) => ({
          id: `season-${s.id}`,
          type: 'season',
          label: s.name ? `Season ${s.number}: ${s.name}` : `Season ${s.number}`,
          sublabel: `Season #${s.number}`,
          badge: 'Season',
          badgeType: 'info',
          expanded: false,
          loading: false,
          loaded: false,
          children: [],
          data: s,
          runnerId: node.runnerId,
          parentId: node.id,
        }));
        break;
      }

      case 'season': {
        const episodes = await api.listEpisodes(node.data.id);
        node.badge = `${episodes.length} episodes`;

        node.children = episodes.map((ep: Episode) => ({
          id: `episode-${ep.id}`,
          type: 'episode',
          label: ep.name ? `Ep ${ep.number}: ${ep.name}` : `Episode ${ep.number}`,
          sublabel: `Episode #${ep.number}`,
          badge: 'Episode',
          badgeType: 'info',
          expanded: false,
          loading: false,
          loaded: false,
          children: [],
          data: ep,
          runnerId: node.runnerId,
          parentId: node.id,
        }));
        break;
      }

      case 'episode': {
        const scenes = await api.listScenes(node.data.id);
        node.badge = `${scenes.length} scenes`;

        node.children = scenes.map((sc: Scene) => ({
          id: `scene-${sc.id}`,
          type: 'scene',
          label: sc.name ? `Scene ${sc.number}: ${sc.name}` : `Scene ${sc.number}`,
          sublabel: sc.description || undefined,
          badge: 'Scene',
          badgeType: 'info',
          expanded: false,
          loading: false,
          loaded: false,
          children: [],
          data: sc,
          runnerId: node.runnerId,
          parentId: node.id,
        }));
        break;
      }

      case 'scene': {
        const takes = await api.listTakes(node.data.id);
        node.badge = `${takes.length} takes`;

        node.children = takes.map((t: Take) => ({
          id: `take-${t.id}`,
          type: 'take',
          label: `Take #${t.take_number}`,
          sublabel: t.status ? `Status: ${t.status}` : undefined,
          badge: t.status,
          badgeType: t.status === 'completed' ? 'success' : t.status === 'failed' ? 'warn' : 'info',
          expanded: false,
          loading: false,
          loaded: true,
          children: [],
          data: t,
          runnerId: node.runnerId,
          parentId: node.id,
        }));
        break;
      }
    }
  }

  // --- Node Selection & Video Triggering ---
  function selectNode(node: TreeNode) {
    selectedNode = node;

    if (node.type === 'enclave_asset') {
      const assetId = node.data?.id || node.data?.name || node.label;
      playAsset(assetId, node.data?.byte_length);
    } else if (node.type === 'take') {
      // If the take has a referenced video file or image, we can stream it
      const assetId = node.data?.image || node.data?.id;
      if (assetId && assetId.endsWith('.mp4')) {
        playAsset(assetId);
      }
    }
  }

  function playAsset(id: string, totalBytes?: number) {
    selectedAssetId = id;
    isLiveStreaming = true;
    isReady = false;
    streamFileSize = totalBytes ? formatBytes(totalBytes) : '';

    // Stream directly via the high performance HTTP range endpoint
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

  function getRunnerName(runnerId?: string): string {
    if (!runnerId) return 'Unknown Runner';
    const r = runnersList.find((x) => x.id === runnerId);
    return r?.name || runnerId;
  }

  async function deleteEnclaveAsset(node: TreeNode | null) {
    if (!node) return;
    const runnerId = node.runnerId;
    const assetId = node.data?.id || node.label;
    if (!runnerId || !assetId) return;
    if (!confirm(`Are you sure you want to delete asset "${assetId}" from runner "${getRunnerName(runnerId)}"?`)) {
      return;
    }
    try {
      delete runnerAssetsMap[runnerId];
      const tenantId = sessionState.selectedTenantId;
      const userUid = sessionState.data?.uid;
      if (!tenantId || !userUid) return;

      let client = runnerClients.get(runnerId);
      if (!client) {
        client = new RtiWebRtcClient(tenantId, userUid, runnerId);
        runnerClients.set(runnerId, client);
        await client.connect();
      }

      await client.deleteAsset(assetId);
      if (selectedAssetId === assetId) {
        selectedAssetId = null;
        assetUrl = '';
      }
      selectedNode = null;
      await loadRunnersTree();
    } catch (err) {
      globalError = err instanceof Error ? err.message : 'Failed to delete asset';
    }
  }

  async function uploadEnclaveAsset(node: TreeNode | null, e: Event) {
    if (!node) return;
    const input = e.target as HTMLInputElement;
    const file = input?.files?.[0];
    const runnerId = node.runnerId;
    if (!file || !runnerId) return;

    try {
      isLiveStreaming = true;
      delete runnerAssetsMap[runnerId];
      const tenantId = sessionState.selectedTenantId;
      const userUid = sessionState.data?.uid;
      if (!tenantId || !userUid) return;

      let client = runnerClients.get(runnerId);
      if (!client) {
        client = new RtiWebRtcClient(tenantId, userUid, runnerId);
        runnerClients.set(runnerId, client);
        await client.connect();
      }

      await client.uploadAsset(file);
      await loadRunnersTree();
      isLiveStreaming = false;
      alert(`Uploaded "${file.name}" to runner "${getRunnerName(runnerId)}"!`);
    } catch (err) {
      isLiveStreaming = false;
      globalError = err instanceof Error ? err.message : 'Failed to upload asset';
    } finally {
      input.value = '';
    }
  }

  // Get Breadcrumb path for selected node
  function getBreadcrumbPath(node: TreeNode | null): string[] {
    if (!node) return [];
    const path: string[] = [node.label];
    let curr = node;

    function findParent(treeList: TreeNode[], parentId?: string): TreeNode | null {
      if (!parentId) return null;
      for (const item of treeList) {
        if (item.id === parentId) return item;
        const found = findParent(item.children, parentId);
        if (found) return found;
      }
      return null;
    }

    while (curr.parentId) {
      const parent = findParent(tree, curr.parentId);
      if (parent) {
        path.unshift(parent.label);
        curr = parent;
      } else {
        break;
      }
    }
    return path;
  }
</script>

<svelte:head>
  <title>Assets & Hierarchy · RTI Studio</title>
</svelte:head>

<AppShell>
  <div class="header-section">
    <div>
      <p class="eyebrow">ASSETS & HIERARCHY</p>
      <h1>Asset & Workspace Explorer</h1>
      <p class="intro">
        Browse runners, projects, scenes, takes, and stream video assets on demand.
      </p>
    </div>
    <div class="actions">
      <button class="button refresh-btn" onclick={loadRunnersTree} disabled={loadingTree}>
        {loadingTree ? 'Refreshing...' : '🔄 Refresh Runners'}
      </button>
    </div>
  </div>

  {#if globalError}
    <div class="error-banner">
      <strong>Error:</strong> {globalError}
    </div>
  {/if}

  <div class="explorer-layout">
    <!-- LEFT PANE: TREE VIEW -->
    <aside class="tree-panel">
      <div class="tree-header">
        <h2>Runners & Hierarchy</h2>
        <span class="count-pill">{tree.length} {tree.length === 1 ? 'Runner' : 'Runners'}</span>
      </div>

      {#if loadingTree}
        <div class="loading-state">
          <div class="spinner"></div>
          <p>Discovering runners...</p>
        </div>
      {:else if tree.length === 0}
        <div class="empty-state">
          <p>No runners registered.</p>
          <small>Start a runner desktop application to stream assets.</small>
        </div>
      {:else}
        <div class="tree-container">
          {#each tree as runnerNode (runnerNode.id)}
            <!-- RUNNER NODE -->
            <div class="tree-node-wrapper">
              <div
                class="tree-node runner-level"
                class:selected={selectedNode?.id === runnerNode.id}
                onclick={() => selectNode(runnerNode)}
                role="button"
                tabindex="0"
                onkeydown={(e) => e.key === 'Enter' && selectNode(runnerNode)}>
                <button
                  class="toggle-arrow"
                  onclick={(e) => toggleNode(runnerNode, e)}
                  aria-label="Toggle node">
                  {runnerNode.expanded ? '▼' : '▶'}
                </button>
                <span class="status-indicator {runnerNode.badgeType}"></span>
                <div class="node-content">
                  <span class="node-title">{runnerNode.label}</span>
                  {#if runnerNode.data?.stats?.inventory_count !== undefined}
                    <span class="node-meta">
                      {runnerNode.data.stats.inventory_count} models · {runnerNode.data.stats.active_jobs_count} active
                    </span>
                  {/if}
                </div>
                {#if runnerNode.loading}
                  <span class="node-spinner">⏳</span>
                {:else if runnerNode.badge}
                  <span class="badge {runnerNode.badgeType}">{runnerNode.badge}</span>
                {/if}
              </div>

              <!-- RUNNER CHILDREN (Enclave & Projects) -->
              {#if runnerNode.expanded}
                <div class="tree-children">
                  {#each runnerNode.children as childGroup (childGroup.id)}
                    <div class="tree-node-wrapper">
                      <div
                        class="tree-node group-level"
                        class:selected={selectedNode?.id === childGroup.id}
                        onclick={() => selectNode(childGroup)}
                        role="button"
                        tabindex="0"
                        onkeydown={(e) => e.key === 'Enter' && selectNode(childGroup)}>
                        <button
                          class="toggle-arrow"
                          onclick={(e) => toggleNode(childGroup, e)}
                          aria-label="Toggle node">
                          {childGroup.expanded ? '▼' : '▶'}
                        </button>
                        <span class="icon">
                          {childGroup.type === 'enclave_root' ? '📦' : '🎬'}
                        </span>
                        <div class="node-content">
                          <span class="node-title">{childGroup.label}</span>
                        </div>
                        {#if childGroup.loading}
                          <span class="node-spinner">⏳</span>
                        {:else if childGroup.badge}
                          <span class="badge {childGroup.badgeType}">{childGroup.badge}</span>
                        {/if}
                      </div>

                      <!-- LEVEL 2 CHILDREN (Enclave files or Projects) -->
                      {#if childGroup.expanded}
                        <div class="tree-children">
                          {#if childGroup.children.length === 0 && !childGroup.loading}
                            <div class="empty-child-msg">No items found.</div>
                          {/if}

                          {#each childGroup.children as l2Child (l2Child.id)}
                            <!-- ENCLAVE ASSET ITEM -->
                            {#if l2Child.type === 'enclave_asset'}
                              <div
                                class="tree-node asset-item"
                                class:selected={selectedNode?.id === l2Child.id}
                                onclick={() => selectNode(l2Child)}
                                role="button"
                                tabindex="0"
                                onkeydown={(e) => e.key === 'Enter' && selectNode(l2Child)}>
                                <span class="leaf-indent"></span>
                                <span class="icon">🎥</span>
                                <div class="node-content">
                                  <span class="node-title">{l2Child.label}</span>
                                </div>
                                {#if l2Child.sublabel}
                                  <span class="file-size-tag">{l2Child.sublabel}</span>
                                {/if}
                              </div>

                            <!-- PROJECT ITEM -->
                            {:else if l2Child.type === 'project'}
                              <div class="tree-node-wrapper">
                                <div
                                  class="tree-node project-level"
                                  class:selected={selectedNode?.id === l2Child.id}
                                  onclick={() => selectNode(l2Child)}
                                  role="button"
                                  tabindex="0"
                                  onkeydown={(e) => e.key === 'Enter' && selectNode(l2Child)}>
                                  <button
                                    class="toggle-arrow"
                                    onclick={(e) => toggleNode(l2Child, e)}
                                    aria-label="Toggle node">
                                    {l2Child.expanded ? '▼' : '▶'}
                                  </button>
                                  <span class="icon">📁</span>
                                  <div class="node-content">
                                    <span class="node-title">{l2Child.label}</span>
                                  </div>
                                  {#if l2Child.loading}
                                    <span class="node-spinner">⏳</span>
                                  {:else if l2Child.badge}
                                    <span class="badge {l2Child.badgeType}">{l2Child.badge}</span>
                                  {/if}
                                </div>

                                <!-- SEASONS -->
                                {#if l2Child.expanded}
                                  <div class="tree-children">
                                    {#each l2Child.children as season (season.id)}
                                      <div class="tree-node-wrapper">
                                        <div
                                          class="tree-node season-level"
                                          class:selected={selectedNode?.id === season.id}
                                          onclick={() => selectNode(season)}
                                          role="button"
                                          tabindex="0"
                                          onkeydown={(e) => e.key === 'Enter' && selectNode(season)}>
                                          <button
                                            class="toggle-arrow"
                                            onclick={(e) => toggleNode(season, e)}
                                            aria-label="Toggle node">
                                            {season.expanded ? '▼' : '▶'}
                                          </button>
                                          <span class="icon">🎞️</span>
                                          <div class="node-content">
                                            <span class="node-title">{season.label}</span>
                                          </div>
                                          {#if season.loading}
                                            <span class="node-spinner">⏳</span>
                                          {:else if season.badge}
                                            <span class="badge {season.badgeType}">{season.badge}</span>
                                          {/if}
                                        </div>

                                        <!-- EPISODES -->
                                        {#if season.expanded}
                                          <div class="tree-children">
                                            {#each season.children as episode (episode.id)}
                                              <div class="tree-node-wrapper">
                                                <div
                                                  class="tree-node episode-level"
                                                  class:selected={selectedNode?.id === episode.id}
                                                  onclick={() => selectNode(episode)}
                                                  role="button"
                                                  tabindex="0"
                                                  onkeydown={(e) => e.key === 'Enter' && selectNode(episode)}>
                                                  <button
                                                    class="toggle-arrow"
                                                    onclick={(e) => toggleNode(episode, e)}
                                                    aria-label="Toggle node">
                                                    {episode.expanded ? '▼' : '▶'}
                                                  </button>
                                                  <span class="icon">📺</span>
                                                  <div class="node-content">
                                                    <span class="node-title">{episode.label}</span>
                                                  </div>
                                                  {#if episode.loading}
                                                    <span class="node-spinner">⏳</span>
                                                  {:else if episode.badge}
                                                    <span class="badge {episode.badgeType}">{episode.badge}</span>
                                                  {/if}
                                                </div>

                                                <!-- SCENES -->
                                                {#if episode.expanded}
                                                  <div class="tree-children">
                                                    {#each episode.children as scene (scene.id)}
                                                      <div class="tree-node-wrapper">
                                                        <div
                                                          class="tree-node scene-level"
                                                          class:selected={selectedNode?.id === scene.id}
                                                          onclick={() => selectNode(scene)}
                                                          role="button"
                                                          tabindex="0"
                                                          onkeydown={(e) => e.key === 'Enter' && selectNode(scene)}>
                                                          <button
                                                            class="toggle-arrow"
                                                            onclick={(e) => toggleNode(scene, e)}
                                                            aria-label="Toggle node">
                                                            {scene.expanded ? '▼' : '▶'}
                                                          </button>
                                                          <span class="icon">🎭</span>
                                                          <div class="node-content">
                                                            <span class="node-title">{scene.label}</span>
                                                          </div>
                                                          {#if scene.loading}
                                                            <span class="node-spinner">⏳</span>
                                                          {:else if scene.badge}
                                                            <span class="badge {scene.badgeType}">{scene.badge}</span>
                                                          {/if}
                                                        </div>

                                                        <!-- TAKES -->
                                                        {#if scene.expanded}
                                                          <div class="tree-children">
                                                            {#each scene.children as take (take.id)}
                                                              <div
                                                                class="tree-node take-item"
                                                                class:selected={selectedNode?.id === take.id}
                                                                onclick={() => selectNode(take)}
                                                                role="button"
                                                                tabindex="0"
                                                                onkeydown={(e) => e.key === 'Enter' && selectNode(take)}>
                                                                <span class="leaf-indent"></span>
                                                                <span class="icon">🎬</span>
                                                                <div class="node-content">
                                                                  <span class="node-title">{take.label}</span>
                                                                </div>
                                                                {#if take.badge}
                                                                  <span class="badge {take.badgeType}">{take.badge}</span>
                                                                {/if}
                                                              </div>
                                                            {/each}
                                                          </div>
                                                        {/if}
                                                      </div>
                                                    {/each}
                                                  </div>
                                                {/if}
                                              </div>
                                            {/each}
                                          </div>
                                        {/if}
                                      </div>
                                    {/each}
                                  </div>
                                {/if}
                              </div>
                            {/if}
                          {/each}
                        </div>
                      {/if}
                    </div>
                  {/each}
                </div>
              {/if}
            </div>
          {/each}
        </div>
      {/if}
    </aside>

    <!-- RIGHT PANE: DETAIL & PREVIEW INSPECTOR -->
    <main class="detail-panel">
      <!-- Breadcrumb Bar -->
      <nav class="breadcrumb-bar">
        <span class="breadcrumb-root">Workspace</span>
        {#each getBreadcrumbPath(selectedNode) as part}
          <span class="breadcrumb-sep">/</span>
          <span class="breadcrumb-item">{part}</span>
        {/each}
      </nav>

      {#if !selectedNode}
        <div class="no-selection-card">
          <span class="placeholder-icon">📂</span>
          <h3>No Item Selected</h3>
          <p>Select any runner, project, scene, take, or asset from the tree to view properties and stream video.</p>
        </div>
      {:else}
        <!-- DYNAMIC INSPECTOR HEADER -->
        <section class="card inspector-header">
          <div class="header-main">
            <div class="type-pill">{selectedNode.type.replace('_', ' ').toUpperCase()}</div>
            <h2>{selectedNode.label}</h2>
            {#if selectedNode.sublabel}
              <p class="sublabel-text">{selectedNode.sublabel}</p>
            {/if}
          </div>

          {#if selectedNode.type === 'enclave_asset'}
            <button
              class="button delete-runner-btn"
              onclick={() => deleteEnclaveAsset(selectedNode)}>
              🗑️ Delete Asset
            </button>
          {:else if selectedNode.type === 'enclave_root'}
            <label class="button upload-action-btn">
              📤 Upload Asset to Runner
              <input type="file" onchange={(e) => uploadEnclaveAsset(selectedNode, e)} style="display: none;" />
            </label>
          {/if}
        </section>

        <!-- VIDEO STREAMING SECTION -->
        {#if selectedAssetId}
          <section class="card video-section">
            <div class="video-header">
              <div>
                <h3>Preview: {selectedAssetId}</h3>
                {#if streamFileSize}
                  <span class="file-size-pill">File Size: {streamFileSize}</span>
                {/if}
              </div>
              <div class="stream-badge">
                {#if isLiveStreaming}
                  <span class="live-tag streaming">🔴 LIVE STREAMING</span>
                {:else if isReady}
                  <span class="live-tag ready">🟢 LIVE STREAM READY</span>
                {/if}
              </div>
            </div>

            <!-- HTML5 Video Player with Native HTTP Range Scrubbing -->
            <div class="player-wrapper">
              <!-- svelte-ignore a11y_media_has_caption -->
              <video
                bind:this={videoElement}
                src={assetUrl}
                controls
                autoplay
                playsinline
                onloadeddata={handleVideoReady}
                onplaying={handleVideoReady}
                class="video-player">
              </video>
            </div>
          </section>
        {/if}

        <!-- DETAILED NODE PROPERTIES -->
        <section class="card properties-card">
          <h3>Properties</h3>
          <div class="prop-grid">
            <div class="prop-item">
              <span class="prop-label">Node Type</span>
              <span class="prop-value">{selectedNode.type}</span>
            </div>
            <div class="prop-item">
              <span class="prop-label">Identifier</span>
              <span class="prop-value mono">{selectedNode.id}</span>
            </div>

            {#if selectedNode.runnerId && selectedNode.type !== 'runner'}
              <div class="prop-item">
                <span class="prop-label">Host Runner</span>
                <span class="prop-value">{getRunnerName(selectedNode.runnerId)}</span>
              </div>
            {/if}

            {#if selectedNode.type === 'runner'}
              <div class="prop-item">
                <span class="prop-label">Status</span>
                <span class="prop-value badge {selectedNode.badgeType}">{selectedNode.badge}</span>
              </div>
              <div class="prop-item">
                <span class="prop-label">Installed Models</span>
                <span class="prop-value">{selectedNode.data?.runner?.inventory?.length || 0}</span>
              </div>
              <div class="prop-item">
                <span class="prop-label">Last Seen</span>
                <span class="prop-value">{selectedNode.data?.runner?.last_seen_at || 'Recently'}</span>
              </div>
            {/if}

            {#if selectedNode.type === 'take'}
              <div class="prop-item">
                <span class="prop-label">Take Number</span>
                <span class="prop-value">#{selectedNode.data?.take_number}</span>
              </div>
              <div class="prop-item">
                <span class="prop-label">Status</span>
                <span class="prop-value badge {selectedNode.badgeType}">{selectedNode.data?.status}</span>
              </div>
              {#if selectedNode.data?.duration}
                <div class="prop-item">
                  <span class="prop-label">Duration</span>
                  <span class="prop-value">{selectedNode.data.duration}</span>
                </div>
              {/if}
              {#if selectedNode.data?.res}
                <div class="prop-item">
                  <span class="prop-label">Resolution</span>
                  <span class="prop-value">{selectedNode.data.res}</span>
                </div>
              {/if}
            {/if}

            {#if selectedNode.type === 'scene'}
              <div class="prop-item full-width">
                <span class="prop-label">Scene Content / Script</span>
                <div class="prop-box">{selectedNode.data?.content || selectedNode.data?.description || 'No prompt set.'}</div>
              </div>
            {/if}
          </div>
        </section>
      {/if}
    </main>
  </div>

  <Footer />
</AppShell>

<style>
  .eyebrow { color: #91a9ff; font-size: .75rem; letter-spacing: .16em; font-weight: 600; margin-bottom: 4px; }
  h1 { margin: 0 0 6px 0; font-size: clamp(1.8rem, 4vw, 2.6rem); font-weight: 700; color: #fff; }
  .intro { color: #bac5df; margin: 0; line-height: 1.5; font-size: 0.95rem; }

  .header-section {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    margin-bottom: 24px;
    gap: 16px;
    flex-wrap: wrap;
  }

  .button {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 10px 16px;
    border-radius: 8px;
    background: #3853a6;
    border: 1px solid #4a67c5;
    color: #fff;
    font-weight: 600;
    font-size: 0.88rem;
    cursor: pointer;
    transition: background 0.15s ease, transform 0.1s ease;
  }
  .button:hover:not(:disabled) { background: #4a67c5; transform: translateY(-1px); }
  .button:disabled { opacity: 0.5; cursor: not-allowed; }
  .refresh-btn { background: #1e2538; border-color: #313a52; color: #dce5ff; }
  .refresh-btn:hover:not(:disabled) { background: #2a344d; }

  .error-banner {
    background: rgba(220, 38, 38, 0.15);
    border: 1px solid #dc2626;
    color: #fca5a5;
    padding: 12px 16px;
    border-radius: 8px;
    margin-bottom: 20px;
    font-size: 0.9rem;
  }

  /* Two Column Layout */
  .explorer-layout {
    display: grid;
    grid-template-columns: 360px 1fr;
    gap: 20px;
    align-items: start;
    min-height: 600px;
  }

  @media (max-width: 900px) {
    .explorer-layout {
      grid-template-columns: 1fr;
    }
  }

  /* Left Tree Panel */
  .tree-panel {
    background: #111522;
    border: 1px solid #20273c;
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    max-height: 800px;
  }

  .tree-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 18px;
    background: #161c2e;
    border-bottom: 1px solid #20273c;
  }
  .tree-header h2 {
    font-size: 0.95rem;
    font-weight: 700;
    color: #dce5ff;
    margin: 0;
  }
  .count-pill {
    font-size: 0.75rem;
    padding: 2px 8px;
    border-radius: 12px;
    background: #242c44;
    color: #91a9ff;
    font-weight: 600;
  }

  .tree-container {
    padding: 10px 8px;
    overflow-y: auto;
    max-height: 720px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .tree-node-wrapper {
    display: flex;
    flex-direction: column;
  }

  .tree-node {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 10px;
    border-radius: 6px;
    cursor: pointer;
    user-select: none;
    transition: background 0.12s ease;
    color: #dce5ff;
    font-size: 0.88rem;
  }
  .tree-node:hover {
    background: #1a2236;
  }
  .tree-node.selected {
    background: #273663;
    color: #ffffff;
    font-weight: 600;
  }

  .runner-level { font-weight: 600; }
  .group-level { font-weight: 500; color: #b8c4e4; }
  .project-level { color: #d0dbff; }
  .season-level, .episode-level, .scene-level { color: #bac5df; }
  .take-item, .asset-item { font-size: 0.84rem; color: #ccd7f5; }

  .tree-children {
    margin-left: 18px;
    border-left: 1px solid #242e47;
    padding-left: 4px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .toggle-arrow {
    background: none;
    border: none;
    color: #7987a8;
    cursor: pointer;
    padding: 0;
    width: 16px;
    font-size: 0.65rem;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: color 0.15s ease;
  }
  .toggle-arrow:hover { color: #fff; }
  .leaf-indent { width: 16px; display: inline-block; }

  .node-content {
    display: flex;
    flex-direction: column;
    flex: 1;
    overflow: hidden;
  }
  .node-title {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .node-meta {
    font-size: 0.72rem;
    color: #8391b2;
    font-weight: normal;
  }

  .status-indicator {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .status-indicator.active { background: #22c55e; box-shadow: 0 0 6px #22c55e; }
  .status-indicator.idle { background: #64748b; }

  .badge {
    font-size: 0.7rem;
    padding: 2px 6px;
    border-radius: 4px;
    font-weight: 600;
    background: #242c44;
    color: #91a9ff;
    flex-shrink: 0;
  }
  .badge.success { background: rgba(34, 197, 94, 0.15); color: #4ade80; }
  .badge.warn { background: rgba(239, 68, 68, 0.15); color: #f87171; }
  .badge.active { background: rgba(34, 197, 94, 0.15); color: #4ade80; }
  .badge.idle { background: #242c44; color: #94a3b8; }

  .file-size-tag {
    font-size: 0.75rem;
    color: #8da4d8;
    margin-left: auto;
    font-family: monospace;
  }

  .empty-child-msg {
    font-size: 0.78rem;
    color: #6d7b9b;
    padding: 6px 12px;
    font-style: italic;
  }

  .loading-state, .empty-state {
    padding: 40px 20px;
    text-align: center;
    color: #8da4d8;
  }
  .spinner {
    width: 24px;
    height: 24px;
    border: 3px solid #242e47;
    border-top-color: #4a67c5;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin: 0 auto 12px auto;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Right Detail Panel */
  .detail-panel {
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  .breadcrumb-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 16px;
    background: #111522;
    border: 1px solid #20273c;
    border-radius: 8px;
    font-size: 0.82rem;
    color: #8da4d8;
    overflow-x: auto;
    white-space: nowrap;
  }
  .breadcrumb-root { font-weight: 600; color: #91a9ff; }
  .breadcrumb-sep { color: #435070; }
  .breadcrumb-item { color: #dce5ff; }

  .card {
    background: #111522;
    border: 1px solid #20273c;
    border-radius: 12px;
    padding: 20px;
  }

  .inspector-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
  }
  .type-pill {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: #91a9ff;
    margin-bottom: 4px;
  }
  .inspector-header h2 {
    margin: 0 0 4px 0;
    font-size: 1.4rem;
    color: #fff;
  }
  .sublabel-text {
    margin: 0;
    font-size: 0.88rem;
    color: #9ab0dc;
  }
  .stream-action-btn {
    background: #16a34a;
    border-color: #22c55e;
  }
  .stream-action-btn:hover {
    background: #22c55e;
  }
  .upload-action-btn {
    background: #3853a6;
    border-color: #4a67c5;
    color: #fff;
    cursor: pointer;
  }
  .upload-action-btn:hover {
    background: #4a67c5;
  }
  .delete-runner-btn {
    background: transparent;
    border-color: #dc2626;
    color: #f87171;
    cursor: pointer;
  }
  .delete-runner-btn:hover {
    background: #dc2626;
    color: #fff;
  }

  .no-selection-card {
    padding: 60px 20px;
    text-align: center;
    background: #111522;
    border: 1px dashed #28324e;
    border-radius: 12px;
    color: #8da4d8;
  }
  .placeholder-icon { font-size: 2.5rem; display: block; margin-bottom: 12px; }

  /* Video Stream Section */
  .video-section {
    padding: 20px;
  }
  .video-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
  }
  .video-header h3 { margin: 0 0 4px 0; font-size: 1.1rem; color: #fff; }
  .file-size-pill { font-size: 0.8rem; color: #91a9ff; font-family: monospace; }
  .live-tag {
    font-size: 0.75rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 20px;
    color: #fff;
  }
  .live-tag.streaming { background: #dc2626; }
  .live-tag.ready { background: #16a34a; }

  .player-wrapper {
    background: #000;
    border-radius: 8px;
    overflow: hidden;
    box-shadow: 0 10px 30px rgba(0,0,0,0.7);
  }
  .video-player {
    width: 100%;
    max-height: 480px;
    display: block;
  }

  /* Properties Card */
  .properties-card h3 {
    margin: 0 0 16px 0;
    font-size: 1rem;
    font-weight: 700;
    color: #dce5ff;
    border-bottom: 1px solid #20273c;
    padding-bottom: 8px;
  }
  .prop-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: 14px;
  }
  .prop-item {
    display: flex;
    flex-direction: column;
    gap: 4px;
    background: #161c2e;
    padding: 10px 14px;
    border-radius: 8px;
    border: 1px solid #222b42;
  }
  .prop-item.full-width {
    grid-column: 1 / -1;
  }
  .prop-label {
    font-size: 0.72rem;
    color: #8da4d8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
  }
  .prop-value {
    font-size: 0.88rem;
    color: #ffffff;
    word-break: break-all;
  }
  .prop-value.mono {
    font-family: monospace;
    font-size: 0.82rem;
    color: #ccd7f5;
  }
  .prop-box {
    margin-top: 4px;
    padding: 8px 12px;
    background: #0b0e17;
    border: 1px solid #20273c;
    border-radius: 6px;
    font-size: 0.85rem;
    color: #ccd7f5;
    line-height: 1.5;
  }
</style>
