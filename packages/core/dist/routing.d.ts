export interface RoutableRunner {
    id: string;
    name: string;
    status: string;
    capabilities: Record<string, unknown>;
    inventory: ReadonlyArray<object>;
}
export interface LoraRequirement {
    name: string;
    strength?: number;
    start_step?: number;
    end_step?: number;
}
export interface JobRoutingRequirements {
    modelId?: string;
    loras?: LoraRequirement[];
    jobType?: string;
    explicitRunnerId?: string | null;
}
export interface RunnerRoutingResult {
    runnerId: string | null;
    routed: boolean;
    reason?: string;
    missingLoras?: string[];
}
export declare function canonicalModelFamily(rawModelId: string): string;
export declare function runnerSupportsJob(runner: RoutableRunner, req: {
    modelId?: string;
    loras?: LoraRequirement[];
    jobType?: string;
}): {
    ok: boolean;
    missingModel?: string;
    missingLoras?: string[];
};
/**
 * Capability- & LoRA-aware runner selector.
 * - Preserves explicit `runner_id` when supplied.
 * - Filters online runners by installed `.safetensors` model family and `available_loras`.
 * - Spreads eligible equal-tier runners round-robin so multi-GPU clusters parallelize automatically.
 */
export declare function selectRunnerForJob(runners: ReadonlyArray<RoutableRunner>, req: JobRoutingRequirements): RunnerRoutingResult;
export declare function isJobCompatibleWithRunner(runner: RoutableRunner, job: {
    job_type: string;
    payload: Record<string, unknown>;
}): boolean;
export declare function sanitizeUploadAssetId(raw: string): string;
export declare function buildWebRtcUploadPlan(runners: ReadonlyArray<RoutableRunner>, baseUrl: string, args: Record<string, unknown>): Record<string, unknown>;
