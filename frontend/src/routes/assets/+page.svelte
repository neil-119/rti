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
  import { RtiWebRtcClient, isAllowedMediaFile } from '$lib/webrtc';
  import { scoreIntelligentMatch, intelligentMatch } from '$lib/search';

  // --- Types for Lazy Loaded Tree ---
  type NodeType =
    | 'runner'
    | 'enclave_root'
    | 'enclave_asset'
    | 'enclave_more'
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
    badgeType?: 'active' | 'idle' | 'offline' | 'info' | 'success' | 'warn';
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

  // Media Preview State
  let assetUrl = $state<string>('');
  let selectedAssetId = $state<string>('');
  let streamFileSize = $state<string>('');
  let isLiveStreaming = $state(false);
  let isReady = $state(false);
  let videoElement = $state<HTMLVideoElement | null>(null);

  function getAssetMediaType(id: string): 'image' | 'video' | 'audio' | 'other' {
    const lower = (id || '').toLowerCase();
    if (['.jpg', '.jpeg', '.png', '.gif', '.webp', '.svg', '.bmp', '.ico', '.tiff', '.tif', '.avif'].some((ext) => lower.endsWith(ext))) {
      return 'image';
    }
    if (['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v', '.flv', '.wmv', '.ts', '.3gp'].some((ext) => lower.endsWith(ext))) {
      return 'video';
    }
    if (['.mp3', '.wav', '.ogg', '.flac', '.aac', '.m4a', '.wma', '.opus', '.mka'].some((ext) => lower.endsWith(ext))) {
      return 'audio';
    }
    return 'other';
  }

  let assetMediaType = $derived(getAssetMediaType(selectedAssetId));

  // Search State & Distributed Map/Reduce Matching
  let searchQuery = $state('');

  interface MatchedAssetItem {
    id: string;
    name: string;
    runnerId: string;
    runnerName: string;
    byteLength?: number;
    score?: number;
    node: TreeNode;
  }

  // Distributed Map/Reduce Search:
  // Map step: filter & score assets concurrently across all online runners
  // Reduce step: deduplicate by (runnerId, assetId) and sort globally by relevance score descending
  let searchResults = $derived.by(() => {
    const q = searchQuery.trim();
    if (!q) return [];

    const mapped: MatchedAssetItem[] = [];
    for (const [runnerId, assets] of Object.entries(runnerAssetsMap)) {
      const runner = runnersList.find((r) => r.id === runnerId);
      const rName = runner?.name || runnerId;
      for (const a of assets) {
        const name = a.name || a.id || String(a);
        const matchRes = scoreIntelligentMatch(name, q);
        if (matchRes.matched) {
          mapped.push({
            id: a.id || name,
            name,
            runnerId,
            runnerName: rName,
            byteLength: a.byte_length,
            score: matchRes.score,
            node: {
              id: `asset-${runnerId}-${a.id || name}`,
              type: 'enclave_asset',
              label: name,
              sublabel: a.byte_length ? formatBytes(a.byte_length) : undefined,
              badge: a.byte_length ? formatBytes(a.byte_length) : 'File',
              badgeType: 'success',
              expanded: false,
              loading: false,
              loaded: true,
              children: [],
              data: a,
              runnerId,
            },
          });
        }
      }
    }

    // Reduce step
    const seen = new Set<string>();
    const reduced: MatchedAssetItem[] = [];
    mapped.sort((a, b) => (b.score || 0) - (a.score || 0));
    for (const item of mapped) {
      const key = `${item.runnerId}:${item.id}`;
      if (!seen.has(key)) {
        seen.add(key);
        reduced.push(item);
      }
    }
    return reduced;
  });

  $effect(() => {
    if (searchQuery.trim() && runnersList.length > 0) {
      for (const r of runnersList) {
        if (!runnerAssetsMap[r.id] && r.status === 'active') {
          void getRunnerEnclaveAssets(r.id);
        }
      }
    }
  });

  // --- Enclave Asset Browser (Virtual Infinite Scrolling) ---
  let browserSearchQuery = $state('');
  let browserSortBy = $state<'recent' | 'oldest' | 'name_asc' | 'name_desc' | 'size_desc'>('recent');
  let browserViewMode = $state<'grid' | 'table'>('grid');
  let browserVisibleCount = $state(24);
  let sentinelElement = $state<HTMLDivElement | null>(null);

  let browserRunnerId = $derived(
    selectedNode?.runnerId || (selectedNode?.type === 'runner' ? selectedNode.id.replace('runner-', '') : '')
  );

  let browserRawAssets = $derived(
    browserRunnerId ? (runnerAssetsMap[browserRunnerId] || []) : []
  );

  let browserFilteredAssets = $derived.by(() => {
    let list = [...browserRawAssets];
    const q = browserSearchQuery.trim();
    if (q) {
      list = list.filter((a) => intelligentMatch(a.name || a.id || String(a), q));
    }
    switch (browserSortBy) {
      case 'recent':
        list.sort((a, b) => (b.modified_at || 0) - (a.modified_at || 0));
        break;
      case 'oldest':
        list.sort((a, b) => (a.modified_at || 0) - (b.modified_at || 0));
        break;
      case 'name_asc':
        list.sort((a, b) => (a.name || a.id || '').localeCompare(b.name || b.id || ''));
        break;
      case 'name_desc':
        list.sort((a, b) => (b.name || b.id || '').localeCompare(a.name || a.id || ''));
        break;
      case 'size_desc':
        list.sort((a, b) => (b.byte_length || 0) - (a.byte_length || 0));
        break;
    }
    return list;
  });

  let browserVisibleAssets = $derived(
    browserFilteredAssets.slice(0, browserVisibleCount)
  );

  $effect(() => {
    if (sentinelElement) {
      const observer = new IntersectionObserver(
        (entries) => {
          if (entries[0]?.isIntersecting) {
            if (browserVisibleCount < browserFilteredAssets.length) {
              browserVisibleCount += 24;
            }
          }
        },
        { rootMargin: '300px' }
      );
      observer.observe(sentinelElement);
      return () => observer.disconnect();
    }
  });

  function previewAssetFromBrowser(asset: any, runnerId: string) {
    const assetId = asset.id || asset.name || String(asset);
    const node: TreeNode = {
      id: `asset-${runnerId}-${assetId}`,
      type: 'enclave_asset',
      label: assetId,
      sublabel: asset.byte_length ? formatBytes(asset.byte_length) : undefined,
      badge: asset.byte_length ? formatBytes(asset.byte_length) : 'File',
      badgeType: 'success',
      expanded: false,
      loading: false,
      loaded: true,
      children: [],
      data: asset,
      runnerId,
    };
    selectNode(node);
  }

  // Upload Modal & Progress State
  let showUploadModal = $state(false);
  let uploadFileName = $state('');
  let uploadTargetRunner = $state('');
  let uploadBytesUploaded = $state(0);
  let uploadBytesTotal = $state(0);
  let uploadPercentage = $state(0);
  let uploadStatus = $state<'uploading' | 'finishing' | 'success' | 'error'>('uploading');
  let uploadErrorMessage = $state('');
  let pollInterval: ReturnType<typeof setInterval> | null = null;

  const api = createRtiApiClient();

  onMount(async () => {
    await loadRunnersTree(true);
    pollInterval = setInterval(() => {
      // Do not auto-poll while user is actively performing an upload
      if (!showUploadModal) {
        void loadRunnersTree(false);
      }
    }, 4000);
  });

  onDestroy(() => {
    if (pollInterval) {
      clearInterval(pollInterval);
      pollInterval = null;
    }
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

  // --- Initial Tree Loading & Non-destructive Reconciliation ---
  async function loadRunnersTree(isInitial = false) {
    if (isInitial && tree.length === 0) {
      loadingTree = true;
    }
    if (isInitial) {
      globalError = '';
    }
    try {
      const runners = await api.listRunners();
      runnersList = runners;

      // Reconcile tree in-place to preserve user expansion and selection state
      const currentRunnerIds = new Set(runners.map((r) => r.id));

      // Remove runners that no longer exist
      tree = tree.filter((node) => node.runnerId && currentRunnerIds.has(node.runnerId));

      for (const r of runners) {
        let stats: RunnerStats | null = null;
        try {
          stats = await api.getRunnerStats(r.id);
        } catch {
          // stats optional
        }

        const isOnline = r.status === 'active';
        const badge = isOnline ? 'Online' : 'Offline';
        const badgeType = isOnline ? 'active' : 'offline';

        const existing = tree.find((n) => n.runnerId === r.id);
        if (existing) {
          existing.label = r.name || `Runner ${r.id.slice(0, 8)}`;
          existing.badge = badge;
          existing.badgeType = badgeType;
          existing.data = { runner: r, stats };
          if (!isOnline) {
            existing.expanded = false;
            existing.children = [];
            existing.loaded = false;
          }
          if (selectedNode && selectedNode.id === existing.id) {
            selectedNode.label = existing.label;
            selectedNode.badge = existing.badge;
            selectedNode.badgeType = existing.badgeType;
            selectedNode.data = existing.data;
          }
        } else {
          const runnerNode: TreeNode = {
            id: `runner-${r.id}`,
            type: 'runner',
            label: r.name || `Runner ${r.id.slice(0, 8)}`,
            sublabel: r.id,
            badge,
            badgeType,
            expanded: false,
            loading: false,
            loaded: false,
            children: [],
            data: { runner: r, stats },
            runnerId: r.id,
          };
          tree.push(runnerNode);
        }
      }

      if (tree.length > 0 && !selectedNode) {
        selectNode(tree[0]);
        if (isInitial && tree[0].badgeType === 'active') {
          await toggleNode(tree[0]);
        }
      }
    } catch (err) {
      if (isInitial) {
        globalError = err instanceof Error ? err.message : 'Failed to load runners';
      }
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

    // Offline runners cannot be expanded
    if (node.type === 'runner' && (node.badge === 'Offline' || node.badgeType === 'offline')) {
      return;
    }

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

        // Sort by modified_at descending (most recently uploaded first)
        const sorted = [...assets].sort((a: any, b: any) => (b.modified_at || 0) - (a.modified_at || 0));
        
        // Show top 10 most recent assets
        const top10 = sorted.slice(0, 10);
        const children: TreeNode[] = top10.map((a: any) => ({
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

        if (sorted.length > 10) {
          children.push({
            id: `more-enclave-${runnerId}`,
            type: 'enclave_more',
            label: `View all ${sorted.length} assets...`,
            sublabel: `+${sorted.length - 10} more assets`,
            badge: 'More',
            badgeType: 'info',
            expanded: false,
            loading: false,
            loaded: true,
            children: [],
            data: { runnerId, totalCount: sorted.length },
            runnerId,
            parentId: node.id,
          });
        }

        node.children = children;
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

  // --- Node Selection & Media Playback ---
  function clearSelectedMedia() {
    selectedAssetId = '';
    assetUrl = '';
    streamFileSize = '';
    isLiveStreaming = false;
    isReady = false;
    if (videoElement) {
      videoElement.pause();
      videoElement.src = '';
    }
  }

  let copiedPath = $state(false);

  function getAssetFullPath(node: TreeNode | null): string {
    if (!node) return '';
    if (node.data?.path) return node.data.path;
    if (node.runnerId && runnerAssetsMap[node.runnerId]) {
      const assetId = node.data?.id || node.data?.name || node.label;
      const found = runnerAssetsMap[node.runnerId].find(
        (a) => (a.id || a.name) === assetId
      );
      if (found?.path) return found.path;
    }
    return '';
  }

  function copyPathToClipboard(path: string) {
    if (!path) return;
    if (navigator.clipboard) {
      void navigator.clipboard.writeText(path);
    }
    copiedPath = true;
    setTimeout(() => {
      copiedPath = false;
    }, 2000);
  }

  function selectNode(node: TreeNode) {
    selectedNode = node;

    if (node.type === 'enclave_asset') {
      const assetId = node.data?.id || node.data?.name || node.label;
      playAsset(assetId, node.data?.byte_length, node);
    } else if (node.type === 'enclave_root' || node.type === 'enclave_more') {
      clearSelectedMedia();
      browserVisibleCount = 24;
      browserSearchQuery = '';
      if (node.runnerId && !runnerAssetsMap[node.runnerId]) {
        void getRunnerEnclaveAssets(node.runnerId);
      }
    } else if (node.type === 'take') {
      const assetId = node.data?.image || node.data?.id;
      if (assetId) {
        playAsset(assetId);
      } else {
        clearSelectedMedia();
      }
    } else {
      clearSelectedMedia();
    }
  }

  async function deleteEnclaveAssetDirect(runnerId: string, assetId: string) {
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
      if (!client || !client.isOpen()) {
        if (client) client.close();
        client = new RtiWebRtcClient(tenantId, userUid, runnerId);
        runnerClients.set(runnerId, client);
        await client.connect();
      }

      await client.deleteAsset(assetId);
      if (selectedAssetId === assetId) {
        clearSelectedMedia();
      }
      await refreshEnclaveRootNode(runnerId);
      await loadRunnersTree();
    } catch (err) {
      globalError = err instanceof Error ? err.message : 'Failed to delete asset';
    }
  }

  function playAsset(id: string, totalBytes?: number, node?: TreeNode) {
    selectedAssetId = id;
    const type = getAssetMediaType(id);
    if (type === 'image') {
      isLiveStreaming = false;
      isReady = true;
    } else {
      isLiveStreaming = true;
      isReady = false;
    }
    streamFileSize = totalBytes ? formatBytes(totalBytes) : '';

    // Stream directly via the high performance HTTP range endpoint
    assetUrl = `http://127.0.0.1:13338/assets/${encodeURIComponent(id)}`;

    // Proactively query metadata if path is not yet known on the node
    if (node && !node.data?.path) {
      fetch(`http://127.0.0.1:13338/assets-meta/${encodeURIComponent(id)}`)
        .then((res) => res.json())
        .then((data) => {
          if (data?.path) {
            if (!node.data) node.data = {};
            node.data.path = data.path;
            if (node.runnerId && runnerAssetsMap[node.runnerId]) {
              const item = runnerAssetsMap[node.runnerId].find((a) => (a.id || a.name) === id);
              if (item) item.path = data.path;
            }
          }
        })
        .catch(() => {});
    }

    if (type === 'video' && videoElement) {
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

  async function refreshEnclaveRootNode(runnerId: string) {
    delete runnerAssetsMap[runnerId];
    const runnerNode = tree.find((n) => n.runnerId === runnerId);
    if (runnerNode && runnerNode.children) {
      const enclaveRoot = runnerNode.children.find((c) => c.type === 'enclave_root');
      if (enclaveRoot) {
        const assets = await getRunnerEnclaveAssets(runnerId);
        enclaveRoot.badge = `${assets.length} assets`;
        enclaveRoot.loaded = true;
        enclaveRoot.children = assets.map((a: any) => ({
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
          parentId: enclaveRoot.id,
        }));
      }
    }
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
      if (!client || !client.isOpen()) {
        if (client) client.close();
        client = new RtiWebRtcClient(tenantId, userUid, runnerId);
        runnerClients.set(runnerId, client);
        await client.connect();
      }

      await client.deleteAsset(assetId);
      if (selectedAssetId === assetId) {
        clearSelectedMedia();
      }
      selectedNode = null;
      await refreshEnclaveRootNode(runnerId);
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

    if (!isAllowedMediaFile(file)) {
      uploadFileName = file.name;
      uploadTargetRunner = getRunnerName(runnerId);
      uploadStatus = 'error';
      uploadErrorMessage = 'Unsupported file format. Only images, videos, and audio files are permitted.';
      showUploadModal = true;
      input.value = '';
      return;
    }

    uploadFileName = file.name;
    uploadTargetRunner = getRunnerName(runnerId);
    uploadBytesUploaded = 0;
    uploadBytesTotal = file.size;
    uploadPercentage = 0;
    uploadStatus = 'uploading';
    uploadErrorMessage = '';
    showUploadModal = true;

    try {
      delete runnerAssetsMap[runnerId];
      const tenantId = sessionState.selectedTenantId;
      const userUid = sessionState.data?.uid;
      if (!tenantId || !userUid) throw new Error('Unauthenticated session');

      let client = runnerClients.get(runnerId);
      if (!client || !client.isOpen()) {
        if (client) client.close();
        client = new RtiWebRtcClient(tenantId, userUid, runnerId);
        runnerClients.set(runnerId, client);
        await client.connect();
      }

      await client.uploadAsset(file, (uploaded, total) => {
        uploadBytesUploaded = uploaded;
        uploadBytesTotal = total;
        uploadPercentage = Math.min(100, Math.round((uploaded / total) * 100));
        if (uploaded >= total) {
          uploadStatus = 'finishing';
        }
      });

      uploadStatus = 'success';
      await refreshEnclaveRootNode(runnerId);
      await loadRunnersTree();
      setTimeout(() => {
        if (showUploadModal && uploadStatus === 'success') {
          showUploadModal = false;
        }
      }, 1500);
    } catch (err) {
      uploadStatus = 'error';
      uploadErrorMessage = err instanceof Error ? err.message : 'Failed to upload asset';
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

      <!-- INTELLIGENT ASSET SEARCH BAR -->
      <div class="search-bar-container">
        <div class="search-input-wrapper">
          <span class="search-input-icon">🔍</span>
          <input
            type="text"
            bind:value={searchQuery}
            placeholder="Search assets..."
            aria-label="Search assets..."
            class="search-input"
          />
          {#if searchQuery}
            <button class="clear-search-btn" onclick={() => (searchQuery = '')} aria-label="Clear search">✕</button>
          {/if}
        </div>
      </div>

      {#if searchQuery.trim()}
        <!-- SEARCH RESULTS VIEW -->
        <div class="search-results-container">
          <div class="search-results-header">
            <span class="search-results-title">Search Results</span>
            <span class="badge success">{searchResults.length} {searchResults.length === 1 ? 'match' : 'matches'}</span>
          </div>

          {#if searchResults.length === 0}
            <div class="search-empty-state">
              <span class="search-empty-icon">🔍</span>
              <p>No assets matching "<strong>{searchQuery}</strong>"</p>
              <small>Try partial names, spaces for symbols, or omitting file extensions.</small>
            </div>
          {:else}
            <div class="search-results-list">
              {#each searchResults as item (item.id + item.runnerId)}
                <div
                  class="search-result-item"
                  class:selected={selectedAssetId === item.id || selectedNode?.id === item.node.id}
                  onclick={() => selectNode(item.node)}
                  role="button"
                  tabindex="0"
                  onkeydown={(e) => e.key === 'Enter' && selectNode(item.node)}>
                  <span class="search-item-icon">
                    {#if getAssetMediaType(item.name) === 'image'}
                      🖼️
                    {:else if getAssetMediaType(item.name) === 'audio'}
                      🎵
                    {:else}
                      🎬
                    {/if}
                  </span>
                  <div class="search-item-info">
                    <span class="search-item-name">{item.name}</span>
                    <span class="search-item-runner">Host: {item.runnerName}</span>
                  </div>
                  {#if item.byteLength}
                    <span class="file-size-tag">{formatBytes(item.byteLength)}</span>
                  {/if}
                </div>
              {/each}
            </div>
          {/if}
        </div>
      {:else if loadingTree}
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
                {#if runnerNode.badgeType === 'active'}
                  <button
                    class="toggle-arrow"
                    onclick={(e) => toggleNode(runnerNode, e)}
                    aria-label="Toggle node">
                    {runnerNode.expanded ? '▼' : '▶'}
                  </button>
                {:else}
                  <span class="leaf-indent"></span>
                {/if}
                <span class="status-indicator {runnerNode.badgeType}"></span>
                <div class="node-content">
                  <span class="node-title">{runnerNode.label}</span>
                  {#if runnerNode.badgeType === 'offline'}
                    <span class="node-meta offline-meta">Offline</span>
                  {:else if runnerNode.data?.stats?.inventory_count !== undefined}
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
              {#if runnerNode.expanded && runnerNode.badgeType === 'active'}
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
                            <!-- ENCLAVE MORE BUTTON ITEM -->
                            {#if l2Child.type === 'enclave_more'}
                              <div
                                class="tree-node more-item"
                                class:selected={selectedNode?.id === l2Child.id}
                                onclick={() => selectNode(l2Child)}
                                role="button"
                                tabindex="0"
                                onkeydown={(e) => e.key === 'Enter' && selectNode(l2Child)}>
                                <span class="leaf-indent"></span>
                                <span class="icon">📂</span>
                                <div class="node-content">
                                  <span class="node-title more-title">{l2Child.label}</span>
                                </div>
                                <span class="badge info">Browser</span>
                              </div>

                            <!-- ENCLAVE ASSET ITEM -->
                            {:else if l2Child.type === 'enclave_asset'}
                              <div
                                class="tree-node asset-item"
                                class:selected={selectedNode?.id === l2Child.id}
                                onclick={() => selectNode(l2Child)}
                                role="button"
                                tabindex="0"
                                onkeydown={(e) => e.key === 'Enter' && selectNode(l2Child)}>
                                <span class="leaf-indent"></span>
                                <span class="icon">
                                  {#if getAssetMediaType(l2Child.label) === 'image'}
                                    🖼️
                                  {:else if getAssetMediaType(l2Child.label) === 'audio'}
                                    🎵
                                  {:else}
                                    🎬
                                  {/if}
                                </span>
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
              <input
                type="file"
                accept="image/*,video/*,audio/*,.mp4,.mov,.avi,.mkv,.webm,.m4v,.flv,.wmv,.ts,.3gp,.png,.jpg,.jpeg,.gif,.webp,.svg,.bmp,.ico,.tiff,.tif,.avif,.mp3,.wav,.ogg,.flac,.aac,.m4a,.wma,.opus,.mka"
                onchange={(e) => uploadEnclaveAsset(selectedNode, e)}
                style="display: none;"
              />
            </label>
          {:else if selectedNode.type === 'enclave_more'}
            <label class="button upload-action-btn">
              📤 Upload Asset to Runner
              <input
                type="file"
                accept="image/*,video/*,audio/*,.mp4,.mov,.avi,.mkv,.webm,.m4v,.flv,.wmv,.ts,.3gp,.png,.jpg,.jpeg,.gif,.webp,.svg,.bmp,.ico,.tiff,.tif,.avif,.mp3,.wav,.ogg,.flac,.aac,.m4a,.wma,.opus,.mka"
                onchange={(e) => uploadEnclaveAsset(selectedNode, e)}
                style="display: none;"
              />
            </label>
          {/if}
        </section>

        <!-- ENCLAVE ASSET BROWSER (VIRTUAL INFINITE SCROLLING) -->
        {#if selectedNode && (selectedNode.type === 'enclave_root' || selectedNode.type === 'enclave_more')}
          <section class="card asset-browser-section">
            <div class="asset-browser-header">
              <div class="browser-title-area">
                <h3>📦 Enclave Asset Browser · {getRunnerName(browserRunnerId)}</h3>
                <span class="browser-count-pill">
                  Showing {browserVisibleAssets.length} of {browserFilteredAssets.length} assets
                  {#if browserRawAssets.length !== browserFilteredAssets.length}
                    (filtered from {browserRawAssets.length})
                  {/if}
                </span>
              </div>

              <div class="browser-controls-row">
                <div class="browser-search-box">
                  <span class="search-mini-icon">🔍</span>
                  <input
                    type="text"
                    bind:value={browserSearchQuery}
                    placeholder="Filter runner assets..."
                    class="browser-filter-input"
                  />
                  {#if browserSearchQuery}
                    <button class="clear-mini-btn" onclick={() => (browserSearchQuery = '')}>✕</button>
                  {/if}
                </div>

                <div class="browser-sort-box">
                  <span class="sort-label">Sort:</span>
                  <select bind:value={browserSortBy} class="browser-select">
                    <option value="recent">Most Recent First</option>
                    <option value="oldest">Oldest First</option>
                    <option value="name_asc">Name (A → Z)</option>
                    <option value="name_desc">Name (Z → A)</option>
                    <option value="size_desc">File Size (Largest)</option>
                  </select>
                </div>

                <div class="view-mode-toggle">
                  <button
                    type="button"
                    class="view-btn"
                    class:active={browserViewMode === 'grid'}
                    onclick={() => (browserViewMode = 'grid')}
                    title="Grid View">
                    ⊞ Grid
                  </button>
                  <button
                    type="button"
                    class="view-btn"
                    class:active={browserViewMode === 'table'}
                    onclick={() => (browserViewMode = 'table')}
                    title="Table View">
                    ≡ List
                  </button>
                </div>
              </div>
            </div>

            <!-- ASSET BROWSER BODY -->
            {#if browserFilteredAssets.length === 0}
              <div class="browser-empty-state">
                <span class="empty-icon">📦</span>
                <h4>{browserRawAssets.length === 0 ? 'No Enclave Assets' : 'No Matching Assets'}</h4>
                <p>{browserRawAssets.length === 0 ? 'No assets have been uploaded to this runner yet.' : `No assets matched "${browserSearchQuery}".`}</p>
              </div>
            {:else if browserViewMode === 'grid'}
              <div class="asset-grid-container">
                {#each browserVisibleAssets as asset (asset.id || asset.name)}
                  {@const mediaType = getAssetMediaType(asset.id || asset.name)}
                  <div
                    class="asset-card"
                    class:selected={selectedAssetId === (asset.id || asset.name)}
                    onclick={() => previewAssetFromBrowser(asset, browserRunnerId)}
                    role="button"
                    tabindex="0"
                    onkeydown={(e) => e.key === 'Enter' && previewAssetFromBrowser(asset, browserRunnerId)}>
                    
                    <div class="asset-card-thumb">
                      {#if mediaType === 'image'}
                        <img
                          src={`http://127.0.0.1:13338/assets/${encodeURIComponent(asset.id || asset.name)}`}
                          alt={asset.name || asset.id}
                          loading="lazy"
                          class="thumb-img"
                        />
                      {:else if mediaType === 'video'}
                        <div class="video-thumb-placeholder">
                          <span class="play-icon-overlay">▶</span>
                          <span class="video-type-tag">VIDEO</span>
                        </div>
                      {:else if mediaType === 'audio'}
                        <div class="audio-thumb-placeholder">
                          <span class="audio-icon-overlay">🎵</span>
                          <span class="audio-type-tag">AUDIO</span>
                        </div>
                      {:else}
                        <div class="generic-thumb-placeholder">
                          <span>📄</span>
                        </div>
                      {/if}
                    </div>

                    <div class="asset-card-info">
                      <span class="asset-card-name" title={asset.name || asset.id}>{asset.name || asset.id}</span>
                      <div class="asset-card-meta">
                        <span class="meta-size">{asset.byte_length ? formatBytes(asset.byte_length) : 'File'}</span>
                        {#if asset.modified_at}
                          <span class="meta-date">{new Date(asset.modified_at * 1000).toLocaleDateString()}</span>
                        {/if}
                      </div>
                      {#if asset.path}
                        <div class="card-path-row">
                          <span class="card-path-text mono" title={asset.path}>{asset.path}</span>
                        </div>
                      {/if}
                    </div>

                    <div class="asset-card-actions">
                      <button
                        type="button"
                        class="card-btn preview-btn"
                        onclick={(e) => { e.stopPropagation(); previewAssetFromBrowser(asset, browserRunnerId); }}>
                        ▶ Preview
                      </button>
                      {#if asset.path}
                        <button
                          type="button"
                          class="card-btn copy-btn"
                          onclick={(e) => { e.stopPropagation(); copyPathToClipboard(asset.path); }}
                          title="Copy file path">
                          📋 Copy Path
                        </button>
                      {/if}
                      <button
                        type="button"
                        class="card-btn delete-btn"
                        onclick={(e) => { e.stopPropagation(); deleteEnclaveAssetDirect(browserRunnerId, asset.id || asset.name); }}
                        title="Delete asset">
                        🗑️
                      </button>
                    </div>
                  </div>
                {/each}
              </div>
            {:else}
              <!-- TABLE VIEW -->
              <div class="asset-table-container">
                <table class="asset-table">
                  <thead>
                    <tr>
                      <th>Type</th>
                      <th>Asset Name</th>
                      <th>Size</th>
                      <th>Last Modified</th>
                      <th>Path on Host</th>
                      <th class="actions-col">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {#each browserVisibleAssets as asset (asset.id || asset.name)}
                      {@const mediaType = getAssetMediaType(asset.id || asset.name)}
                      <tr
                        class="asset-table-row"
                        class:selected={selectedAssetId === (asset.id || asset.name)}
                        onclick={() => previewAssetFromBrowser(asset, browserRunnerId)}>
                        <td class="type-cell">
                          {#if mediaType === 'image'}🖼️{:else if mediaType === 'audio'}🎵{:else}🎬{/if}
                        </td>
                        <td class="name-cell">
                          <strong>{asset.name || asset.id}</strong>
                        </td>
                        <td class="size-cell mono">{asset.byte_length ? formatBytes(asset.byte_length) : '-'}</td>
                        <td class="date-cell">{asset.modified_at ? new Date(asset.modified_at * 1000).toLocaleString() : '-'}</td>
                        <td class="path-cell mono" title={asset.path}>{asset.path || '-'}</td>
                        <td class="actions-cell" onclick={(e) => e.stopPropagation()}>
                          <button
                            type="button"
                            class="table-action-btn"
                            onclick={() => previewAssetFromBrowser(asset, browserRunnerId)}>
                            ▶ Preview
                          </button>
                          {#if asset.path}
                            <button
                              type="button"
                              class="table-action-btn"
                              onclick={() => copyPathToClipboard(asset.path)}>
                              📋
                            </button>
                          {/if}
                          <button
                            type="button"
                            class="table-action-btn danger"
                            onclick={() => deleteEnclaveAssetDirect(browserRunnerId, asset.id || asset.name)}>
                            🗑️
                          </button>
                        </td>
                      </tr>
                    {/each}
                  </tbody>
                </table>
              </div>
            {/if}

            <!-- VIRTUAL INFINITE SCROLL SENTINEL -->
            {#if browserVisibleCount < browserFilteredAssets.length}
              <div bind:this={sentinelElement} class="browser-sentinel">
                <div class="spinner-sm"></div>
                <span>Loading more assets from runner ({browserVisibleCount} of {browserFilteredAssets.length})...</span>
              </div>
            {/if}
          </section>
        {:else if selectedAssetId}
          <section class="card video-section">
            <div class="video-header">
              <div>
                <h3>
                  {#if assetMediaType === 'image'}
                    🖼️ Image Preview: {selectedAssetId}
                  {:else if assetMediaType === 'audio'}
                    🎵 Audio Preview: {selectedAssetId}
                  {:else}
                    🎬 Video Preview: {selectedAssetId}
                  {/if}
                </h3>
                {#if streamFileSize}
                  <span class="file-size-pill">File Size: {streamFileSize}</span>
                {/if}
              </div>
              <div class="stream-badge">
                {#if assetMediaType === 'image'}
                  <span class="live-tag ready">🟢 IMAGE READY</span>
                {:else if isLiveStreaming}
                  <span class="live-tag streaming">🔴 LIVE STREAMING</span>
                {:else if isReady}
                  <span class="live-tag ready">🟢 LIVE STREAM READY</span>
                {/if}
              </div>
            </div>

            <!-- Media Viewer (Image / Audio / Video) -->
            <div class="player-wrapper">
              {#if assetMediaType === 'image'}
                <div class="image-viewer-container">
                  <img
                    src={assetUrl}
                    alt={selectedAssetId}
                    class="image-preview"
                    onload={handleVideoReady}
                  />
                </div>
              {:else if assetMediaType === 'audio'}
                <div class="audio-viewer-container">
                  <div class="audio-visualizer-icon">🎵</div>
                  <!-- svelte-ignore a11y_media_has_caption -->
                  <audio
                    src={assetUrl}
                    controls
                    autoplay
                    onloadeddata={handleVideoReady}
                    onplaying={handleVideoReady}
                    class="audio-player">
                  </audio>
                </div>
              {:else}
                <!-- HTML5 Video Player with Native HTTP Range Scrubbing -->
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
              {/if}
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
              {#if selectedNode.badgeType === 'offline'}
                <div class="prop-item full-width offline-notice-item">
                  <span class="prop-label">Connection Notice</span>
                  <div class="offline-notice-box">
                    <span>⚪ Runner is currently offline. Start the runner on the host machine to access local enclave assets and hierarchy.</span>
                  </div>
                </div>
              {/if}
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

            {#if selectedNode.type === 'enclave_asset'}
              <div class="prop-item full-width path-prop-item">
                <span class="prop-label">Full Path on Host Runner</span>
                <div class="path-box">
                  <span class="path-icon">📍</span>
                  <span class="path-text mono">{getAssetFullPath(selectedNode) || 'Resolving path from runner...'}</span>
                  {#if getAssetFullPath(selectedNode)}
                    <button
                      type="button"
                      class="copy-path-btn"
                      class:copied={copiedPath}
                      title="Copy full path to clipboard"
                      onclick={() => copyPathToClipboard(getAssetFullPath(selectedNode))}>
                      {copiedPath ? '✓ Copied!' : '📋 Copy'}
                    </button>
                  {/if}
                </div>
              </div>
            {/if}

            {#if selectedNode.type === 'take' && selectedNode.data?.image}
              <div class="prop-item full-width path-prop-item">
                <span class="prop-label">Asset Source</span>
                <div class="path-box">
                  <span class="path-icon">📍</span>
                  <span class="path-text mono">{selectedNode.data.image}</span>
                  <button
                    type="button"
                    class="copy-path-btn"
                    class:copied={copiedPath}
                    title="Copy path to clipboard"
                    onclick={() => copyPathToClipboard(selectedNode?.data?.image || '')}>
                    {copiedPath ? '✓ Copied!' : '📋 Copy'}
                  </button>
                </div>
              </div>
            {/if}
          </div>
        </section>
      {/if}
    </main>
  </div>

  {#if showUploadModal}
    <div class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="upload-modal-title">
      <div class="upload-modal">
        <div class="modal-header">
          <div class="modal-title-wrap">
            <span class="modal-icon">📤</span>
            <h3 id="upload-modal-title">
              {#if uploadStatus === 'uploading'}
                Uploading Asset to Runner
              {:else if uploadStatus === 'finishing'}
                Finalizing Asset on Runner...
              {:else if uploadStatus === 'success'}
                Upload Complete!
              {:else}
                Upload Failed
              {/if}
            </h3>
          </div>
          {#if uploadStatus === 'success' || uploadStatus === 'error'}
            <button class="modal-close-btn" onclick={() => (showUploadModal = false)} aria-label="Close">✕</button>
          {/if}
        </div>

        <div class="modal-body">
          <div class="upload-meta">
            <div class="upload-file-info">
              <span class="upload-filename">{uploadFileName}</span>
              <span class="upload-filesize">{formatBytes(uploadBytesTotal)}</span>
            </div>
            <div class="upload-target-info">
              Target Runner: <strong class="runner-badge">{uploadTargetRunner}</strong>
            </div>
          </div>

          <div class="progress-container">
            <div class="progress-track">
              <div
                class="progress-fill"
                class:success={uploadStatus === 'success'}
                class:error={uploadStatus === 'error'}
                style="width: {uploadPercentage}%"
              ></div>
            </div>
            <div class="progress-stats">
              <span class="progress-bytes">
                {formatBytes(uploadBytesUploaded)} / {formatBytes(uploadBytesTotal)}
              </span>
              <span class="progress-pct">{uploadPercentage}%</span>
            </div>
          </div>

          {#if uploadStatus === 'uploading' || uploadStatus === 'finishing'}
            <div class="upload-status-row">
              <span class="spinner-small"></span>
              <span class="status-msg">
                {uploadStatus === 'finishing' ? 'Saving & indexing asset in runner storage...' : 'Streaming binary chunks over WebRTC DataChannel...'}
              </span>
            </div>
          {:else if uploadStatus === 'success'}
            <div class="upload-status-row success">
              <span class="status-icon">✓</span>
              <span class="status-msg">Asset securely transferred and stored in runner enclave!</span>
            </div>
          {:else if uploadStatus === 'error'}
            <div class="upload-status-row error">
              <span class="status-icon">⚠</span>
              <span class="status-msg">{uploadErrorMessage}</span>
            </div>
          {/if}
        </div>

        <div class="modal-actions">
          {#if uploadStatus === 'uploading' || uploadStatus === 'finishing'}
            <button class="btn-cancel" onclick={() => (showUploadModal = false)} disabled>
              Transferring...
            </button>
          {:else}
            <button class="btn-primary" onclick={() => (showUploadModal = false)}>
              Close
            </button>
          {/if}
        </div>
      </div>
    </div>
  {/if}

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

  /* Search Bar Styles */
  .search-bar-container {
    padding: 12px 14px;
    background: #131929;
    border-bottom: 1px solid #1f273d;
  }
  .search-input-wrapper {
    position: relative;
    display: flex;
    align-items: center;
    width: 100%;
  }
  .search-input-icon {
    position: absolute;
    left: 10px;
    font-size: 0.85rem;
    color: #7b8cad;
    pointer-events: none;
  }
  .search-input {
    width: 100%;
    padding: 8px 32px 8px 32px;
    background: #0b0f1a;
    border: 1px solid #252f48;
    border-radius: 8px;
    color: #fff;
    font-size: 0.84rem;
    outline: none;
    transition: border-color 0.2s, box-shadow 0.2s;
  }
  .search-input:focus {
    border-color: #4a67c5;
    box-shadow: 0 0 0 2px rgba(74, 103, 197, 0.25);
  }
  .clear-search-btn {
    position: absolute;
    right: 8px;
    background: transparent;
    border: none;
    color: #7b8cad;
    cursor: pointer;
    font-size: 0.85rem;
    padding: 2px 6px;
    border-radius: 4px;
  }
  .clear-search-btn:hover {
    color: #fff;
    background: rgba(255, 255, 255, 0.1);
  }

  /* Search Results List */
  .search-results-container {
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    overflow-y: auto;
    max-height: 700px;
  }
  .search-results-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 6px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
  }
  .search-results-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #8da4d8;
  }
  .search-results-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .search-result-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 9px 12px;
    border-radius: 8px;
    background: #101524;
    border: 1px solid #1e263d;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s, transform 0.1s;
  }
  .search-result-item:hover {
    background: #172036;
    border-color: #384872;
    transform: translateX(2px);
  }
  .search-result-item.selected {
    background: #1a2548;
    border-color: #4a67c5;
    box-shadow: 0 0 10px rgba(74, 103, 197, 0.3);
  }
  .search-item-icon {
    font-size: 1.1rem;
    flex-shrink: 0;
  }
  .search-item-info {
    display: flex;
    flex-direction: column;
    flex: 1;
    overflow: hidden;
  }
  .search-item-name {
    font-size: 0.85rem;
    font-weight: 600;
    color: #e2e8f0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .search-item-runner {
    font-size: 0.72rem;
    color: #7b8cad;
  }
  .search-empty-state {
    padding: 30px 12px;
    text-align: center;
    color: #8da4d8;
  }
  .search-empty-icon {
    font-size: 2rem;
    display: block;
    margin-bottom: 8px;
    opacity: 0.7;
  }
  .search-empty-state p {
    margin: 0 0 6px 0;
    font-size: 0.9rem;
    color: #dce5ff;
  }
  .search-empty-state small {
    font-size: 0.76rem;
    color: #7b8cad;
    line-height: 1.4;
    display: block;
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
  .status-indicator.idle, .status-indicator.offline { background: #64748b; }

  .node-meta.offline-meta {
    color: #64748b;
    font-style: italic;
  }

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
  .badge.idle, .badge.offline { background: #1e2538; color: #7987a8; border: 1px solid #29324c; }

  .offline-notice-item {
    background: #121624;
    border-color: #212940;
  }
  .offline-notice-box {
    margin-top: 4px;
    padding: 10px 12px;
    background: #090c14;
    border: 1px dashed #2c3858;
    border-radius: 6px;
    font-size: 0.82rem;
    color: #8da4d8;
    line-height: 1.5;
  }
  .offline-notice-box code {
    background: #1b233a;
    color: #91a9ff;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: monospace;
    font-size: 0.78rem;
  }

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
  .image-viewer-container {
    background: #080b14;
    border-radius: 8px;
    padding: 16px;
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 200px;
    max-height: 500px;
    overflow: hidden;
  }
  .image-preview {
    max-width: 100%;
    max-height: 460px;
    object-fit: contain;
    border-radius: 6px;
    box-shadow: 0 6px 24px rgba(0,0,0,0.6);
  }
  .audio-viewer-container {
    background: #0d1222;
    border-radius: 8px;
    padding: 32px 20px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 16px;
    border: 1px solid #1f2942;
  }
  .audio-visualizer-icon {
    font-size: 2.8rem;
    animation: pulse 1.8s ease-in-out infinite;
  }
  .audio-player {
    width: 100%;
    max-width: 500px;
    outline: none;
  }
  @keyframes pulse {
    0%, 100% { transform: scale(1); opacity: 0.9; }
    50% { transform: scale(1.1); opacity: 1; }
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

  .path-prop-item {
    background: #0e1322;
    border-color: #1f2b48;
  }
  .path-box {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #070a14;
    border: 1px solid #1c2642;
    border-radius: 8px;
    padding: 8px 12px;
    margin-top: 4px;
    color: #91a9ff;
  }
  .path-icon {
    font-size: 1rem;
    flex-shrink: 0;
  }
  .path-text {
    flex: 1;
    font-size: 0.84rem;
    word-break: break-all;
    user-select: all;
    color: #b4c7f5;
  }
  .copy-path-btn {
    background: #192238;
    border: 1px solid #2d3b60;
    color: #bac7eb;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.76rem;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.15s ease;
  }
  .copy-path-btn:hover {
    background: #253354;
    border-color: #4a67c5;
    color: #fff;
  }
  .copy-path-btn.copied {
    background: #14532d;
    border-color: #22c55e;
    color: #86efac;
  }

  /* Modal Backdrop & Dialog */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(4, 7, 18, 0.82);
    backdrop-filter: blur(6px);
    z-index: 9999;
    display: grid;
    place-items: center;
    padding: 20px;
  }
  .upload-modal {
    background: #101524;
    border: 1px solid #253152;
    border-radius: 16px;
    width: 100%;
    max-width: 480px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6);
    overflow: hidden;
    animation: modalIn 0.2s cubic-bezier(0.16, 1, 0.3, 1);
  }
  @keyframes modalIn {
    from { opacity: 0; transform: translateY(12px) scale(0.97); }
    to { opacity: 1; transform: translateY(0) scale(1); }
  }
  .modal-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 22px;
    border-bottom: 1px solid #1a2238;
    background: #141a2e;
  }
  .modal-title-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .modal-icon {
    font-size: 1.3rem;
  }
  .modal-header h3 {
    margin: 0;
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
  }
  .modal-close-btn {
    background: transparent;
    border: none;
    color: #8da4d8;
    cursor: pointer;
    font-size: 1.1rem;
    padding: 4px 8px;
    border-radius: 6px;
    transition: all 0.15s;
  }
  .modal-close-btn:hover {
    color: #fff;
    background: rgba(255, 255, 255, 0.1);
  }
  .modal-body {
    padding: 22px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .upload-meta {
    display: flex;
    flex-direction: column;
    gap: 8px;
    background: #0b0e17;
    padding: 12px 14px;
    border-radius: 8px;
    border: 1px solid #1d253a;
  }
  .upload-file-info {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  .upload-filename {
    font-weight: 600;
    font-size: 0.95rem;
    color: #e2e8f0;
    word-break: break-all;
  }
  .upload-filesize {
    font-size: 0.8rem;
    color: #8da4d8;
    white-space: nowrap;
  }
  .upload-target-info {
    font-size: 0.82rem;
    color: #94a3b8;
  }
  .runner-badge {
    color: #91a9ff;
    font-weight: 600;
  }
  .progress-container {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .progress-track {
    width: 100%;
    height: 10px;
    background: #1c2438;
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #6366f1, #8b5cf6, #ec4899);
    border-radius: 999px;
    transition: width 0.1s linear;
  }
  .progress-fill.success {
    background: #10b981;
  }
  .progress-fill.error {
    background: #ef4444;
  }
  .progress-stats {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    color: #94a3b8;
    font-weight: 500;
  }
  .progress-pct {
    font-weight: 700;
    color: #ffffff;
  }
  .upload-status-row {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 0.85rem;
    color: #bac5df;
  }
  .upload-status-row.success {
    color: #34d399;
  }
  .upload-status-row.error {
    color: #f87171;
  }
  .status-icon {
    font-size: 1.1rem;
    font-weight: 700;
  }
  .spinner-small {
    width: 14px;
    height: 14px;
    border: 2px solid rgba(255, 255, 255, 0.2);
    border-top-color: #8b5cf6;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    display: inline-block;
  }
  .modal-actions {
    padding: 14px 22px 18px;
    border-top: 1px solid #1a2238;
    display: flex;
    justify-content: flex-end;
    background: #0d1220;
  }
  .btn-cancel {
    padding: 8px 16px;
    background: #1c2438;
    border: 1px solid #283552;
    border-radius: 8px;
    color: #94a3b8;
    font-size: 0.85rem;
    cursor: not-allowed;
  }
  .btn-primary {
    padding: 8px 20px;
    background: #6366f1;
    border: 1px solid #4f46e5;
    border-radius: 8px;
    color: #fff;
    font-weight: 600;
    font-size: 0.88rem;
    cursor: pointer;
    transition: background 0.15s;
  }
  .btn-primary:hover {
    background: #4f46e5;
  }

  /* --- Tree More Button Item --- */
  .tree-node.more-item {
    background: rgba(99, 102, 241, 0.08);
    border: 1px dashed rgba(99, 102, 241, 0.35);
    margin-top: 4px;
    border-radius: 6px;
    padding: 6px 8px;
  }
  .tree-node.more-item:hover {
    background: rgba(99, 102, 241, 0.18);
    border-color: rgba(99, 102, 241, 0.6);
  }
  .more-title {
    color: #a5b4fc;
    font-weight: 600;
    font-size: 0.82rem;
  }

  /* --- Enclave Asset Browser Styles --- */
  .asset-browser-section {
    display: flex;
    flex-direction: column;
    gap: 16px;
    background: #0f1422;
    border: 1px solid #1c2438;
    border-radius: 12px;
    padding: 20px;
  }
  .asset-browser-header {
    display: flex;
    flex-direction: column;
    gap: 14px;
    border-bottom: 1px solid #1e263d;
    padding-bottom: 16px;
  }
  .browser-title-area {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }
  .browser-title-area h3 {
    margin: 0;
    font-size: 1.15rem;
    color: #f1f5f9;
    font-weight: 700;
  }
  .browser-count-pill {
    font-size: 0.78rem;
    color: #8da4d8;
    background: #182035;
    padding: 4px 10px;
    border-radius: 9999px;
    border: 1px solid #232f4e;
  }
  .browser-controls-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  .browser-search-box {
    position: relative;
    display: flex;
    align-items: center;
    flex: 1;
    min-width: 200px;
  }
  .search-mini-icon {
    position: absolute;
    left: 10px;
    font-size: 0.85rem;
    pointer-events: none;
    opacity: 0.6;
  }
  .browser-filter-input {
    width: 100%;
    padding: 7px 30px 7px 32px;
    background: #080b12;
    border: 1px solid #232d47;
    border-radius: 8px;
    color: #f8fafc;
    font-size: 0.85rem;
    outline: none;
    transition: border-color 0.15s ease;
  }
  .browser-filter-input:focus {
    border-color: #6366f1;
  }
  .clear-mini-btn {
    position: absolute;
    right: 8px;
    background: none;
    border: none;
    color: #64748b;
    cursor: pointer;
    font-size: 0.8rem;
    padding: 2px;
  }
  .clear-mini-btn:hover {
    color: #cbd5e1;
  }
  .browser-sort-box {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .sort-label {
    font-size: 0.8rem;
    color: #8da4d8;
  }
  .browser-select {
    background: #080b12;
    border: 1px solid #232d47;
    border-radius: 8px;
    color: #f8fafc;
    padding: 6px 10px;
    font-size: 0.82rem;
    outline: none;
    cursor: pointer;
  }
  .view-mode-toggle {
    display: flex;
    border: 1px solid #232d47;
    border-radius: 8px;
    overflow: hidden;
    background: #080b12;
  }
  .view-btn {
    background: transparent;
    border: none;
    padding: 6px 10px;
    color: #8da4d8;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .view-btn.active {
    background: #232f4e;
    color: #ffffff;
  }
  .upload-action-btn-sm {
    margin-left: auto;
    font-size: 0.82rem;
    padding: 7px 14px;
    cursor: pointer;
    background: #6366f1;
    border-radius: 8px;
    color: white;
    font-weight: 600;
    border: none;
    transition: background 0.15s ease;
  }
  .upload-action-btn-sm:hover {
    background: #4f46e5;
  }

  /* Browser Empty State */
  .browser-empty-state {
    padding: 48px 24px;
    text-align: center;
    background: #090c15;
    border-radius: 8px;
    border: 1px dashed #202b44;
  }
  .browser-empty-state .empty-icon {
    font-size: 2.5rem;
    margin-bottom: 12px;
    display: inline-block;
  }
  .browser-empty-state h4 {
    margin: 0 0 6px 0;
    color: #cbd5e1;
    font-size: 1.05rem;
  }
  .browser-empty-state p {
    margin: 0;
    color: #64748b;
    font-size: 0.85rem;
  }

  /* Asset Grid Layout */
  .asset-grid-container {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: 16px;
  }
  .asset-card {
    display: flex;
    flex-direction: column;
    background: #141a29;
    border: 1px solid #202a42;
    border-radius: 10px;
    overflow: hidden;
    cursor: pointer;
    transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .asset-card:hover {
    transform: translateY(-2px);
    border-color: #43547e;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.4);
  }
  .asset-card.selected {
    border-color: #6366f1;
    box-shadow: 0 0 0 1px #6366f1, 0 6px 18px rgba(99, 102, 241, 0.2);
  }
  .asset-card-thumb {
    height: 120px;
    background: #080b12;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  .thumb-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
  }
  .video-thumb-placeholder,
  .audio-thumb-placeholder,
  .generic-thumb-placeholder {
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #101626 0%, #090d18 100%);
    gap: 8px;
  }
  .play-icon-overlay, .audio-icon-overlay {
    font-size: 1.8rem;
    color: #a5b4fc;
    opacity: 0.9;
  }
  .video-type-tag, .audio-type-tag {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    background: rgba(99, 102, 241, 0.2);
    color: #a5b4fc;
    padding: 2px 6px;
    border-radius: 4px;
  }
  .asset-card-info {
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    flex: 1;
  }
  .asset-card-name {
    font-size: 0.88rem;
    font-weight: 600;
    color: #f1f5f9;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .asset-card-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.75rem;
    color: #8da4d8;
  }
  .card-path-row {
    margin-top: 4px;
    background: #0b0e17;
    padding: 4px 6px;
    border-radius: 4px;
    overflow: hidden;
  }
  .card-path-text {
    font-size: 0.72rem;
    color: #798cb8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    display: block;
  }
  .asset-card-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 8px 12px 12px;
    border-top: 1px solid #1a2238;
    background: #101522;
  }
  .card-btn {
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid transparent;
    transition: all 0.15s ease;
  }
  .card-btn.preview-btn {
    flex: 1;
    background: #202b48;
    color: #ccd7f5;
    border-color: #2e3c63;
  }
  .card-btn.preview-btn:hover {
    background: #2e3c63;
    color: #ffffff;
  }
  .card-btn.copy-btn {
    background: #141b2e;
    color: #8da4d8;
    border-color: #232e4d;
  }
  .card-btn.copy-btn:hover {
    background: #232e4d;
    color: #ffffff;
  }
  .card-btn.delete-btn {
    background: rgba(239, 68, 68, 0.1);
    color: #f87171;
    border-color: rgba(239, 68, 68, 0.2);
    padding: 5px 8px;
  }
  .card-btn.delete-btn:hover {
    background: rgba(239, 68, 68, 0.25);
  }

  /* Table View Styles */
  .asset-table-container {
    overflow-x: auto;
    background: #141a29;
    border: 1px solid #202a42;
    border-radius: 8px;
  }
  .asset-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    text-align: left;
  }
  .asset-table th {
    padding: 10px 14px;
    background: #0c101a;
    color: #8da4d8;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    border-bottom: 1px solid #1e263d;
  }
  .asset-table td {
    padding: 10px 14px;
    border-bottom: 1px solid #1a2238;
    color: #cbd5e1;
  }
  .asset-table-row {
    cursor: pointer;
    transition: background 0.15s ease;
  }
  .asset-table-row:hover {
    background: #1a2238;
  }
  .asset-table-row.selected {
    background: #202a48;
  }
  .type-cell { font-size: 1.1rem; width: 36px; }
  .name-cell strong { color: #f8fafc; }
  .path-cell { max-width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 0.78rem; color: #8da4d8; }
  .table-action-btn {
    padding: 4px 8px;
    border-radius: 6px;
    font-size: 0.74rem;
    background: #1e273e;
    color: #ccd7f5;
    border: 1px solid #2e3a5a;
    cursor: pointer;
    margin-right: 4px;
  }
  .table-action-btn:hover {
    background: #2e3a5a;
    color: white;
  }
  .table-action-btn.danger {
    background: rgba(239, 68, 68, 0.1);
    color: #f87171;
    border-color: rgba(239, 68, 68, 0.2);
  }
  .table-action-btn.danger:hover {
    background: rgba(239, 68, 68, 0.25);
  }

  /* Virtual Infinite Scroll Sentinel */
  .browser-sentinel {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 20px;
    color: #8da4d8;
    font-size: 0.82rem;
    background: #090c14;
    border-radius: 8px;
    border: 1px dashed #1e273e;
    margin-top: 8px;
  }
  .spinner-sm {
    width: 16px;
    height: 16px;
    border: 2px solid rgba(255, 255, 255, 0.15);
    border-top-color: #6366f1;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
</style>
