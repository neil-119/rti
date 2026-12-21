export interface CoreRunnerRecord {
    id: string;
    tenant_id: string;
    name: string;
    status: string;
    capabilities: Record<string, unknown>;
    inventory: Array<Record<string, unknown>>;
    auto_unload_models: boolean;
}
export interface CoreTakeRecord {
    id: string;
    tenant_id: string;
    label: string;
    prompt: string;
    status: string;
    image?: string | null;
}
export interface CoreJobRecord {
    id: string;
    tenant_id: string;
    runner_id: string | null;
    take_id: string;
    job_type: string;
    status: string;
    priority: number;
    payload: Record<string, unknown>;
    created_at: number;
    updated_at: number;
}
export interface CoreProfileRecord {
    id: string;
    tenant_id: string;
    name: string;
}
export interface CoreRunnerReceiptRecord {
    id: string;
    tenant_id: string;
    runner_id: string;
    client_message_id: string;
    kind: string;
    payload: Record<string, unknown>;
    created_at: number;
}
export interface CoreRegisterRunnerInput {
    id?: string;
    tenant_id: string;
    uid: string;
    name: string;
    capabilities: Record<string, unknown>;
    inventory: Array<Record<string, unknown>>;
    auto_unload_models?: boolean;
}
export interface CoreUpdateRunnerPatch {
    name?: string;
    status?: string;
    capabilities?: Record<string, unknown>;
    inventory?: Array<Record<string, unknown>>;
    auto_unload_models?: boolean;
}
export interface CoreCreateTakeAndJobInput {
    take: CoreTakeRecord & {
        uid: string;
        model_id: string;
        stage: string | null;
        progress: number;
        error_message: string | null;
        elapsed_seconds: number | null;
        metadata: Record<string, unknown>;
        created_at: number;
        updated_at: number;
    };
    job: CoreJobRecord;
}
export interface CoreRtiStore {
    listRunners(tenantId: string): Promise<CoreRunnerRecord[]>;
    getRunner(id: string, tenantId: string): Promise<CoreRunnerRecord | null>;
    registerRunner(input: CoreRegisterRunnerInput): Promise<CoreRunnerRecord>;
    updateRunner(id: string, tenantId: string, patch: CoreUpdateRunnerPatch): Promise<CoreRunnerRecord | null>;
    deleteRunner?(id: string, tenantId: string): Promise<boolean>;
    heartbeatRunner(id: string, tenantId: string, inventory?: Array<Record<string, unknown>>, capabilities?: Record<string, unknown>, status?: string): Promise<CoreRunnerRecord | null>;
    ackRunnerInbox(tenantId: string, runnerId: string, jobIds: string[], messageIds: string[]): Promise<{
        jobs_acked: number;
        messages_acked: number;
    }>;
    recordRunnerMessage(input: {
        tenant_id: string;
        runner_id: string;
        client_message_id: string;
        kind: string;
        payload: Record<string, unknown>;
    }): Promise<{
        id: string;
        client_message_id: string;
        created: boolean;
    }>;
    listRunnerReceipts(tenantId: string, runnerId: string): Promise<CoreRunnerReceiptRecord[]>;
    createTakeAndJob(take: CoreCreateTakeAndJobInput['take'], job: CoreCreateTakeAndJobInput['job']): Promise<void>;
    getTake(id: string, tenantId: string): Promise<CoreTakeRecord | null>;
    listTakes(tenantId: string, opts?: {
        status?: string;
        limit?: number;
    }): Promise<CoreTakeRecord[]>;
    cancelJobOrTake(id: string, tenantId: string): Promise<boolean>;
    upsertProfile(profile: {
        id: string;
        tenant_id: string;
        name: string;
        data: Record<string, unknown>;
        created_at: number;
        updated_at: number;
    }): Promise<CoreProfileRecord>;
    getProfile(id: string, tenantId: string): Promise<CoreProfileRecord | null>;
    listProfiles(tenantId: string): Promise<CoreProfileRecord[]>;
    deleteProfile?(id: string, tenantId: string): Promise<boolean>;
}
