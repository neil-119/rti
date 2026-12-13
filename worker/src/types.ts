export interface Env {
  RTI_DB?: D1Database;
  RTI_ASSETS?: R2Bucket;
  RTI_PUBLIC_BASE_URL?: string;
  RTI_ALLOW_TEST_AUTH?: string;
  RTI_API_KEY?: string;
}

export interface AuthContext {
  uid: string;
  tenantId: string;
}

export interface RunnerRecord {
  id: string;
  tenant_id: string;
  uid: string;
  name: string;
  status: string;
  capabilities: Record<string, unknown>;
  inventory: Array<Record<string, unknown>>;
  auto_unload_models: boolean;
  last_seen_at: number;
  created_at: number;
  updated_at: number;
}

export interface TakeRecord {
  id: string;
  tenant_id: string;
  uid: string;
  label: string;
  prompt: string;
  model_id: string;
  status: 'queued' | 'generating' | 'completed' | 'failed' | 'cancelled';
  stage: string | null;
  progress: number;
  image: string | null;
  error_message: string | null;
  elapsed_seconds: number | null;
  metadata: Record<string, unknown>;
  created_at: number;
  updated_at: number;
}

export interface JobRecord {
  id: string;
  tenant_id: string;
  runner_id: string | null;
  take_id: string;
  job_type: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  priority: number;
  payload: Record<string, unknown>;
  created_at: number;
  updated_at: number;
}

export interface ProfileRecord {
  id: string;
  tenant_id: string;
  name: string;
  data: Record<string, unknown>;
  created_at: number;
  updated_at: number;
}

export interface UserRecord {
  id: string;
  email: string;
  name: string;
  gpu: string | null;
  password_hash: string;
  created_at: number;
}

export interface RtiStore {
  createUser(user: UserRecord): Promise<{ created: boolean; user?: Omit<UserRecord, 'password_hash'> }>;
  listRunners(tenantId: string): Promise<RunnerRecord[]>;
  upsertRunner(runner: RunnerRecord): Promise<RunnerRecord>;
  heartbeatRunner(id: string, tenantId: string, inventory?: Array<Record<string, unknown>>, capabilities?: Record<string, unknown>): Promise<boolean>;
  createTakeAndJob(take: TakeRecord, job: JobRecord): Promise<void>;
  getTake(id: string, tenantId: string): Promise<TakeRecord | null>;
  listTakes(tenantId: string, limit?: number): Promise<TakeRecord[]>;
  pollJobForRunner(tenantId: string, runnerId: string): Promise<JobRecord | null>;
  updateJobProgress(jobId: string, tenantId: string, progress: number, stage?: string): Promise<boolean>;
  completeJob(jobId: string, tenantId: string, status: 'completed' | 'failed', asset?: string, errorMessage?: string, elapsedSeconds?: number): Promise<boolean>;
  cancelJobOrTake(id: string, tenantId: string): Promise<boolean>;
  upsertProfile(profile: ProfileRecord): Promise<ProfileRecord>;
  getProfile(id: string, tenantId: string): Promise<ProfileRecord | null>;
  listProfiles(tenantId: string): Promise<ProfileRecord[]>;
}
