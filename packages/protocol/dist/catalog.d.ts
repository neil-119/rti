export interface SafetensorsCatalogModel {
    model_id: string;
    /** Backwards-compatible alias for `model_id` */
    id: string;
    family: string;
    modality: 'video+audio' | 'image' | 'upscale' | 'music' | 'speech';
    weights_format: 'safetensors';
    quantization: string;
    recommended?: boolean;
    files: string[];
    capabilities: string[];
    description: string;
    recommended_defaults?: Record<string, unknown>;
}
export declare const SAFETENSORS_MODEL_CATALOG: SafetensorsCatalogModel[];
/** Canonical family slugs permitted as `model_id` / `inventory[].model_id` without `.safetensors` suffix. */
export declare const ALLOWED_MODEL_FAMILY_IDS: ReadonlySet<string>;
export declare const PROHIBITED_WEIGHT_EXTENSIONS: readonly [".ckpt", ".pt", ".bin", ".pth", ".pickle", ".pkl", ".onnx", ".gguf", ".pb", ".h5", ".npz", ".npy", ".msgpack", ".tflite", ".mlmodel", ".engine", ".plan", ".trt", ".tar", ".zip"];
export declare const ALLOWED_MEDIA_ASSET_EXTENSIONS: ReadonlySet<string>;
export declare const ALLOWED_IMAGE_ASSET_EXTENSIONS: ReadonlySet<string>;
/**
 * Strict allowlist validation for model identifiers (`model_id`, `upscale_model_id`, `inventory[].model_id`).
 * Must either end in `.safetensors` OR match an explicit canonical catalog family slug.
 */
export declare function validateSafetensorsModelId(raw: string, fieldName?: string): void;
/**
 * Strict allowlist validation for explicit weight / latent checkpoint file paths.
 * MUST end in `.safetensors`.
 */
export declare function validateSafetensorsWeightPath(raw: string, fieldName?: string): void;
/**
 * Validate uploaded/served asset filenames (`PUT /assets/*`, `PUT /runners/:id/assets/:asset_id`).
 * Allows only basename filenames (no path segments or traversal) with allowlisted media/safetensors extensions.
 */
export declare function validateAssetFilename(raw: string): string;
/**
 * Validate runner inventory entries strictly against the `.safetensors` allowlist.
 */
export declare function validateRunnerInventory(inventory: unknown): void;
/**
 * Strict allowlist policy validation for take/job/MCP request payloads.
 * Replaces legacy `JSON.stringify()` regex denylisting with field-aware allowlist checks.
 */
export declare function validateSafetensorsPolicy(input: unknown): void;
export declare const assertSafetensorsModelId: typeof validateSafetensorsModelId;
