import { getFirebaseIdToken } from '../auth/firebase.svelte';
import { sessionState } from '../auth/session.svelte';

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

// Domain Models

export interface Project {
  id: string;
  tenant_id: string;
  team_id: string;
  name: string;
  description?: string;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface Season {
  id: string;
  tenant_id: string;
  project_id: string;
  name: string;
  description?: string;
  season_number: number;
  created_at: string;
  updated_at: string;
}

export interface Episode {
  id: string;
  tenant_id: string;
  season_id: string;
  name: string;
  description?: string;
  episode_number: number;
  created_at: string;
  updated_at: string;
}

export interface Scene {
  id: string;
  tenant_id: string;
  episode_id: string;
  name: string;
  description?: string;
  scene_number: number;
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
  job_id?: string;
  job_status?: string;
  artifact_url?: string;
  artifact_content_type?: string;
  name?: string;
  description?: string;
  image?: string;
  pos?: string;
  duration?: string;
  res?: string;
  created_at: string;
  updated_at: string;
}

export class RtiApiClient {
  constructor(
    private readonly baseUrl: string,
    private readonly tokenSource: FirebaseTokenSource = {
      getIdToken: () => getFirebaseIdToken(),
    },
    private readonly tenantIdSource: () => string | null = () => sessionState.selectedTenantId,
  ) {}

  async listTeams(): Promise<any[]> {
    return this.request<any[]>('/teams');
  }

  async createTeam(body: Record<string, unknown>): Promise<any> {
    return this.request<any>('/teams', { method: 'POST', body });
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

  async listScenes(episodeId?: string): Promise<Scene[]> {
    const q = episodeId ? `?episode_id=${encodeURIComponent(episodeId)}` : '';
    return this.request<Scene[]>(`/scenes${q}`);
  }

  async createScene(body: Record<string, unknown>): Promise<Scene> {
    return this.request<Scene>('/scenes', { method: 'POST', body });
  }

  async listTakes(sceneId?: string): Promise<Take[]> {
    const q = sceneId ? `?scene_id=${encodeURIComponent(sceneId)}` : '';
    return this.request<Take[]>(`/takes${q}`);
  }

  async createTake(body: Record<string, unknown>): Promise<Take> {
    return this.request<Take>('/takes', { method: 'POST', body });
  }

  async listRunners(): Promise<unknown[]> {
    return this.request<unknown[]>('/runners');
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

  async getSession(): Promise<unknown> {
    return this.request('/auth/session');
  }

  async createTenant(body: { name: string }): Promise<unknown> {
    return this.request('/auth/tenants', { method: 'POST', body });
  }

  async deleteTenant(id: string): Promise<unknown> {
    return this.request(`/auth/tenants/${encodeURIComponent(id)}`, { method: 'DELETE' });
  }

  private async request<T = unknown>(
    path: string,
    init: { method?: 'POST'; body?: unknown } = {},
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
    
    if (!response.ok) throw new Error(`RTI API request failed (${response.status})`);
    return response.json() as Promise<T>;
  }
}
