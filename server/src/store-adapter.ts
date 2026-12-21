import type {
  CoreRegisterRunnerInput,
  CoreRtiStore,
  CoreRunnerReceiptRecord,
  CoreRunnerRecord,
  CoreTakeRecord,
  CoreUpdateRunnerPatch
} from '@rti/core';
import type { AudioPolicyMode, RtiDatabase, RunnerInventoryItem } from './db.js';

export function createSqliteCoreStore(db: RtiDatabase): CoreRtiStore {
  return {
    async listRunners(tenantId: string): Promise<CoreRunnerRecord[]> {
      return db.listRunners(tenantId) as unknown as CoreRunnerRecord[];
    },

    async getRunner(id: string, tenantId: string): Promise<CoreRunnerRecord | null> {
      return db.getRunner(id, tenantId) as unknown as CoreRunnerRecord | null;
    },

    async registerRunner(input: CoreRegisterRunnerInput): Promise<CoreRunnerRecord> {
      return db.registerRunner({
        tenant_id: input.tenant_id,
        firebase_uid: input.uid,
        name: input.name,
        capabilities: input.capabilities,
        inventory: input.inventory as unknown as RunnerInventoryItem[]
      }) as unknown as CoreRunnerRecord;
    },

    async updateRunner(
      id: string,
      tenantId: string,
      patch: CoreUpdateRunnerPatch
    ): Promise<CoreRunnerRecord | null> {
      return db.updateRunner(
        id,
        {
          ...patch,
          inventory: patch.inventory as unknown as RunnerInventoryItem[] | undefined
        },
        tenantId
      ) as unknown as CoreRunnerRecord | null;
    },

    async deleteRunner(id: string, tenantId: string): Promise<boolean> {
      return db.deleteRunner(id, tenantId);
    },

    async heartbeatRunner(
      id: string,
      tenantId: string,
      inventory?: Array<Record<string, unknown>>,
      capabilities?: Record<string, unknown>,
      status = 'online'
    ): Promise<CoreRunnerRecord | null> {
      if (inventory || capabilities) {
        db.updateRunner(
          id,
          { inventory: inventory as unknown as RunnerInventoryItem[] | undefined, capabilities },
          tenantId
        );
      }
      return db.touchRunnerHeartbeat(id, status, tenantId) as unknown as CoreRunnerRecord | null;
    },

    async ackRunnerInbox(
      tenantId: string,
      runnerId: string,
      jobIds: string[],
      messageIds: string[]
    ): Promise<{ jobs_acked: number; messages_acked: number }> {
      return db.ackRunnerInbox(runnerId, jobIds, messageIds, tenantId);
    },

    async recordRunnerMessage(input: {
      tenant_id: string;
      runner_id: string;
      client_message_id: string;
      kind: string;
      payload: Record<string, unknown>;
    }): Promise<{ id: string; client_message_id: string; created: boolean }> {
      return db.recordRunnerMessage(input);
    },

    async listRunnerReceipts(tenantId: string, runnerId: string): Promise<CoreRunnerReceiptRecord[]> {
      return db.listRunnerReceipts(runnerId, tenantId) as unknown as CoreRunnerReceiptRecord[];
    },

    async createTakeAndJob(take, job): Promise<void> {
      db.createTakeAndJob({
        tenant_id: take.tenant_id,
        label: take.label,
        prompt: take.prompt,
        action: 'Generate',
        runner_id: job.runner_id,
        payload: job.payload
      });
    },

    async getTake(id: string, tenantId: string): Promise<CoreTakeRecord | null> {
      return db.getTake(id, tenantId) as unknown as CoreTakeRecord | null;
    },

    async listTakes(tenantId: string, opts?: { status?: string; limit?: number }): Promise<CoreTakeRecord[]> {
      const rows = db.listTakes(tenantId, opts?.status);
      const sliced = typeof opts?.limit === 'number' ? rows.slice(0, Math.max(0, opts.limit)) : rows;
      return sliced as unknown as CoreTakeRecord[];
    },

    async cancelJobOrTake(id: string, tenantId: string): Promise<boolean> {
      return db.cancelJobOrTake(id, tenantId).cancelled;
    },

    async upsertProfile(profile) {
      const data = profile.data;
      return db.upsertProfile({
        id: profile.id,
        tenant_id: profile.tenant_id,
        name: profile.name,
        character_bible: typeof data.character_bible === 'string' ? data.character_bible : undefined,
        set_bible: typeof data.set_bible === 'string' ? data.set_bible : undefined,
        audio_policy: typeof data.audio_policy === 'string' ? (data.audio_policy as AudioPolicyMode) : undefined,
        forbidden_terms: Array.isArray(data.forbidden_terms) ? data.forbidden_terms.map(String) : undefined,
        reference_image_paths: Array.isArray(data.reference_image_paths)
          ? data.reference_image_paths.map(String)
          : undefined,
        voice_ref_audio: typeof data.voice_ref_audio === 'string' ? data.voice_ref_audio : null,
        default_seed: typeof data.default_seed === 'number' ? data.default_seed : null
      }) as unknown as { id: string; tenant_id: string; name: string };
    },

    async getProfile(id: string, tenantId: string) {
      return db.getProfile(id, tenantId) as unknown as { id: string; tenant_id: string; name: string } | null;
    },

    async listProfiles(tenantId: string) {
      return db.listProfiles(tenantId) as unknown as Array<{ id: string; tenant_id: string; name: string }>;
    },

    async deleteProfile(id: string, tenantId: string): Promise<boolean> {
      return db.deleteProfile(id, tenantId);
    }
  };
}
