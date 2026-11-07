import { getFirebaseIdToken } from '../auth/firebase.svelte';
import { sessionState } from '../auth/session.svelte';
import { PUBLIC_RTI_API_URL } from '$env/static/public';
import { dev } from '$app/environment';

export type FirebaseTokenSource = {
  getIdToken: () => Promise<string>;
};

export type RunnerMessageRequest = {
  client_message_id: string;
  kind: string;
  payload: Record<string, unknown>;
};

export type RunnerMessageResponse = {
  id: string;
  client_message_id: string;
  created: boolean;
};

export interface TenantMembership {
  id: string;
  tenant_id: string;
  firebase_uid: string;
  role: string;
  tenant_name?: string;
}

export interface SessionResponse {
  uid: string;
  memberships: TenantMembership[];
}

// Domain Models

export interface Project {
  id: string;
  tenant_id: string;
  team_id: string;
  name: string;
  description?: string;
  created_at: string;
  updated_at: string;
}

export interface Season {
  id: string;
  tenant_id: string;
  project_id: string;
  name: string;
  number: number;
  created_at: string;
  updated_at: string;
}

export interface Episode {
  id: string;
  tenant_id: string;
  season_id: string;
  name: string;
  number: number;
  render_job_id?: string;
  render_status?: string;
  render_asset_id?: string;
  created_at: string;
  updated_at: string;
}

export interface Scene {
  id: string;
  tenant_id: string;
  episode_id: string;
  name: string;
  description?: string;
  number: number;
  content?: string;
  image?: string;
  pos?: string;
  created_at: string;
  updated_at: string;
}

export interface Take {
  id: string;
  tenant_id: string;
  scene_id: string;
  take_number: number;
  status: string;
  priority?: number;
  job_id?: string;
  job_status?: string;
  image?: string;
  pos?: string;
  duration?: string;
  res?: string;
  quality?: string;
  model_id?: string;
  prompt?: string;
  audio?: boolean;
  audio_duration?: string;
  enable_video?: boolean;
  enable_speech?: boolean;
  video_ambient_audio?: boolean;
  speech_prompt?: string;
  voice_id?: string;
  voice_description?: string;
  reference_audio?: string;
  first_frame?: string;
  references?: string[];
  continuation?: boolean;
  lip_sync?: boolean;
  speed?: number;
  progress?: number;
  step?: number;
  total_steps?: number;
  chunk?: number;
  total_chunks?: number;
  stage?: string;
  character_id?: string;
  character_asset_ids?: string[];
  created_at: string;
  updated_at: string;
}

export type CharacterAssetKind = 'image' | 'audio' | 'video';

export interface CharacterAsset {
  id: string;
  kind: CharacterAssetKind;
  name: string;
  url: string;
  tags: string[];
  reference_text?: string;
  is_default?: boolean;
  created_at?: string;
}

export interface Character {
  id: string;
  tenant_id?: string;
  project_id?: string;
  name: string;
  description?: string;
  avatar_url?: string;
  default_prompt_prefix?: string;
  assets: CharacterAsset[];
  created_at?: string;
  updated_at?: string;
}

export interface CharacterCreate {
  project_id?: string;
  name: string;
  description?: string;
  avatar_url?: string;
  default_prompt_prefix?: string;
}

export interface CharacterUpdate {
  name?: string;
  description?: string;
  avatar_url?: string;
  default_prompt_prefix?: string;
}

export interface CharacterAssetCreate {
  kind: CharacterAssetKind;
  name: string;
  url: string;
  tags: string[];
  reference_text?: string;
  is_default?: boolean;
}

export interface CharacterAssetUpdate {
  name?: string;
  tags?: string[];
  reference_text?: string;
  is_default?: boolean;
}

export interface RunnerJobQueueItem {
  id: string;
  job_type: string;
  model_id?: string;
  status: string;
  priority: number;
  attempts: number;
  created_at: string;
  age_secs: number;
  is_warm: boolean;
  is_starving: boolean;
  is_prioritized: boolean;
  queue_rank?: number;
  lease_expires_at?: string;
  payload?: Record<string, unknown>;
  progress?: number;
  step?: number;
  total_steps?: number;
  chunk?: number;
  total_chunks?: number;
  stage?: string;
}

export interface RunnerQueueResponse {
  runner_id: string;
  runner_name: string;
  capacity: number;
  auto_unload_models?: boolean;
  warm_model_id?: string;
  active_jobs: RunnerJobQueueItem[];
  queued_jobs: RunnerJobQueueItem[];
}

export interface Team {
  id: string;
  tenant_id: string;
  name: string;
  description?: string;
  created_at: string;
  updated_at: string;
}

export interface Runner {
  id: string;
  tenant_id: string;
  firebase_uid: string;
  name: string;
  status: 'active' | 'idle';
  inventory: unknown[];
  last_seen_at: string;
  created_at: string;
  auto_unload_models?: boolean;
}

export interface RunnerStats {
  runner_id: string;
  name: string;
  status: 'active' | 'idle';
  inventory_count: number;
  active_jobs_count: number;
  completed_takes_count: number;
  last_seen_at: string;
}

export class RtiApiError extends Error {
  constructor(public readonly status: number) {
    super(`RTI API request failed (${status})`);
    this.name = 'RtiApiError';
  }
}

export class RtiApiClient {
  constructor(
    private readonly baseUrl: string,
    private readonly tokenSource: FirebaseTokenSource = {
      getIdToken: () => getFirebaseIdToken(),
    },
    private readonly tenantIdSource: () => string | null = () => sessionState.selectedTenantId,
  ) {}

  async listTeams(): Promise<Team[]> {
    return this.request<Team[]>('/teams');
  }

  async createTeam(body: Record<string, unknown>): Promise<Team> {
    return this.request<Team>('/teams', { method: 'POST', body });
  }

  async listProjects(teamId?: string): Promise<Project[]> {
    const q = teamId ? `?team_id=${encodeURIComponent(teamId)}` : '';
    return this.request<Project[]>(`/projects${q}`);
  }

  async getProject(id: string): Promise<Project> {
    return this.request<Project>(`/projects/${encodeURIComponent(id)}`);
  }

  async createProject(body: Record<string, unknown>): Promise<Project> {
    return this.request<Project>('/projects', { method: 'POST', body });
  }

  async listSeasons(projectId?: string): Promise<Season[]> {
    const q = projectId ? `?project_id=${encodeURIComponent(projectId)}` : '';
    return this.request<Season[]>(`/seasons${q}`);
  }

  async createSeason(body: Record<string, unknown>): Promise<Season> {
    return this.request<Season>('/seasons', { method: 'POST', body });
  }

  async listEpisodes(seasonId?: string): Promise<Episode[]> {
    const q = seasonId ? `?season_id=${encodeURIComponent(seasonId)}` : '';
    return this.request<Episode[]>(`/episodes${q}`);
  }

  async createEpisode(body: Record<string, unknown>): Promise<Episode> {
    return this.request<Episode>('/episodes', { method: 'POST', body });
  }

  async renderEpisode(
    episodeId: string,
    transition = 'cut',
    sceneTakes?: Record<string, string>,
  ): Promise<{ job_id: string; status: string; scenes_count: number }> {
    return this.request<{ job_id: string; status: string; scenes_count: number }>(`/episodes/${encodeURIComponent(episodeId)}/render`, {
      method: 'POST',
      body: { transition, scene_takes: sceneTakes },
    });
  }

  async listScenes(episodeId?: string): Promise<Scene[]> {
    const q = episodeId ? `?episode_id=${encodeURIComponent(episodeId)}` : '';
    return this.request<Scene[]>(`/scenes${q}`);
  }

  async createScene(body: Record<string, unknown>): Promise<Scene> {
    return this.request<Scene>('/scenes', { method: 'POST', body });
  }

  async updateScene(sceneId: string, body: Record<string, unknown>): Promise<Scene> {
    return this.request<Scene>(`/scenes/${encodeURIComponent(sceneId)}`, {
      method: 'PATCH',
      body,
    });
  }

  async listTakes(sceneId?: string): Promise<Take[]> {
    const q = sceneId ? `?scene_id=${encodeURIComponent(sceneId)}` : '';
    return this.request<Take[]>(`/takes${q}`);
  }

  async createTake(body: Record<string, unknown>): Promise<Take> {
    return this.request<Take>('/takes', { method: 'POST', body });
  }

  async getTake(takeId: string): Promise<Take> {
    return this.request<Take>(`/takes/${encodeURIComponent(takeId)}`);
  }

  async updateTake(takeId: string, body: Record<string, unknown>): Promise<Take> {
    return this.request<Take>(`/takes/${encodeURIComponent(takeId)}`, {
      method: 'PATCH',
      body,
    });
  }

  async deleteTake(takeId: string): Promise<void> {
    return this.request(`/takes/${encodeURIComponent(takeId)}`, {
      method: 'DELETE',
    });
  }

  async listCharacters(projectId?: string): Promise<Character[]> {
    const q = projectId ? `?project_id=${encodeURIComponent(projectId)}` : '';
    return this.request<Character[]>(`/characters${q}`);
  }

  async getCharacter(id: string): Promise<Character> {
    return this.request<Character>(`/characters/${encodeURIComponent(id)}`);
  }

  async createCharacter(body: CharacterCreate): Promise<Character> {
    return this.request<Character>('/characters', { method: 'POST', body: body as unknown as Record<string, unknown> });
  }

  async updateCharacter(id: string, body: CharacterUpdate): Promise<Character> {
    return this.request<Character>(`/characters/${encodeURIComponent(id)}`, { method: 'PATCH', body: body as unknown as Record<string, unknown> });
  }

  async deleteCharacter(id: string): Promise<void> {
    await this.request<void>(`/characters/${encodeURIComponent(id)}`, { method: 'DELETE' });
  }

  async addCharacterAsset(characterId: string, body: CharacterAssetCreate): Promise<Character> {
    return this.request<Character>(`/characters/${encodeURIComponent(characterId)}/assets`, { method: 'POST', body: body as unknown as Record<string, unknown> });
  }

  async updateCharacterAsset(characterId: string, assetId: string, body: CharacterAssetUpdate): Promise<Character> {
    return this.request<Character>(`/characters/${encodeURIComponent(characterId)}/assets/${encodeURIComponent(assetId)}`, { method: 'PATCH', body: body as unknown as Record<string, unknown> });
  }

  async deleteCharacterAsset(characterId: string, assetId: string): Promise<Character> {
    return this.request<Character>(`/characters/${encodeURIComponent(characterId)}/assets/${encodeURIComponent(assetId)}`, { method: 'DELETE' });
  }

  async prioritizeTake(takeId: string, priority = 1): Promise<Take> {
    return this.request<Take>(`/takes/${encodeURIComponent(takeId)}/prioritize`, {
      method: 'POST',
      body: { priority },
    });
  }

  async prioritizeJob(jobId: string, priority = 1): Promise<unknown> {
    return this.request(`/jobs/${encodeURIComponent(jobId)}/prioritize`, {
      method: 'POST',
      body: { priority },
    });
  }

  async listRunners(): Promise<Runner[]> {
    return this.request<Runner[]>('/runners');
  }

  async getRunnerStats(runnerId: string): Promise<RunnerStats> {
    return this.request<RunnerStats>(`/runners/${encodeURIComponent(runnerId)}/stats`);
  }

  async getRunnerQueue(runnerId: string): Promise<RunnerQueueResponse> {
    return this.request<RunnerQueueResponse>(`/runners/${encodeURIComponent(runnerId)}/queue`);
  }

  async deleteRunner(runnerId: string): Promise<void> {
    return this.request(`/runners/${encodeURIComponent(runnerId)}`, {
      method: 'DELETE',
    });
  }

  async updateRunner(
    runnerId: string,
    updates: { name?: string; auto_unload_models?: boolean; inventory?: unknown[] },
  ): Promise<Runner> {
    return this.request<Runner>(`/runners/${encodeURIComponent(runnerId)}`, {
      method: 'PATCH',
      body: updates,
    });
  }

  async acknowledgeRunner(
    runnerId: string,
    jobIds: string[],
    messageIds: string[],
  ): Promise<{ jobs_acked: number; messages_acked: number }> {
    return this.request(`/runners/${encodeURIComponent(runnerId)}/ack`, {
      method: 'POST',
      body: { job_ids: jobIds, message_ids: messageIds },
    });
  }

  async sendRunnerMessage(
    runnerId: string,
    message: RunnerMessageRequest,
  ): Promise<RunnerMessageResponse> {
    return this.request(`/runners/${encodeURIComponent(runnerId)}/messages`, {
      method: 'POST',
      body: message,
    });
  }

  async getSession(): Promise<SessionResponse> {
    return this.request<SessionResponse>('/auth/session');
  }

  async createTenant(body: { name: string }): Promise<unknown> {
    return this.request('/auth/tenants', { method: 'POST', body });
  }

  async deleteTenant(id: string): Promise<void> {
    await this.request<void>(`/auth/tenants/${encodeURIComponent(id)}`, { method: 'DELETE' });
  }

  async createRunnerCode(codeChallenge: string, state: string, refreshToken?: string): Promise<{ code: string }> {
    return this.request<{ code: string }>('/auth/runner-code', {
      method: 'POST',
      body: {
        code_challenge: codeChallenge,
        state,
        id_token: await this.tokenSource.getIdToken(),
        refresh_token: refreshToken ?? '',
      },
    });
  }

  async createSignalTicket(runnerId?: string): Promise<{ ticket: string; tenant_id: string; peer_id: string }> {
    return this.request<{ ticket: string; tenant_id: string; peer_id: string }>('/api/v1/signal/ticket', {
      method: 'POST',
      body: {
        runner_id: runnerId,
      },
    });
  }

  private async request<T = unknown>(
    path: string,
    init: { method?: 'GET' | 'POST' | 'PATCH' | 'DELETE'; body?: unknown } = {},
  ): Promise<T> {
    const token = await this.tokenSource.getIdToken();
    if (!token.trim()) throw new Error('Firebase authentication is required');

    const headers: Record<string, string> = {
      Authorization: `Bearer ${token}`,
      ...(init.body ? { 'Content-Type': 'application/json' } : {}),
    };

    if (!path.startsWith('/auth/')) {
      const tenantId = this.tenantIdSource();
      if (tenantId) {
        headers['X-RTI-Tenant-Id'] = tenantId;
      }
    }

    const response = await fetch(new URL(path, this.baseUrl), {
      method: init.method ?? 'GET',
      headers,
      body: init.body ? JSON.stringify(init.body) : undefined,
    });
    
    if (response.status === 401 || response.status === 403) {
      throw new Error(`Permission denied (${response.status})`);
    }
    
    if (!response.ok) throw new RtiApiError(response.status);
    if (response.status === 204) return undefined as T;
    const body = await response.text();
    if (!body) return undefined as T;
    return JSON.parse(body) as T;
  }
}

export function validateApiUrl(rawUrl: string | undefined): string {
  if (typeof window !== 'undefined' && window.location?.hostname) {
    const host = window.location.hostname;
    if (host !== 'localhost' && host !== '127.0.0.1') {
      return `http://${host}:8081`;
    }
  }
  if (!rawUrl || !rawUrl.trim()) {
    if (!dev) {
      throw new Error('PUBLIC_RTI_API_URL must be configured in production');
    }
    return 'http://localhost:8081';
  }
  const parsed = new URL(rawUrl);
  const isLoopback = parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1';
  if (!dev && !isLoopback && parsed.protocol !== 'https:') {
    throw new Error('PUBLIC_RTI_API_URL must use HTTPS in production');
  }
  return rawUrl.replace(/\/+$/, '');
}

export function createRtiApiClient(): RtiApiClient {
  return new RtiApiClient(validateApiUrl(PUBLIC_RTI_API_URL));
}
