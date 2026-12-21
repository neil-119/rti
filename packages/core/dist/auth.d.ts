export declare const FIREBASE_JWKS_URL = "https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com";
export type FirebaseJwkEntry = JsonWebKey & {
    kid?: string;
    kty?: string;
    use?: string;
    alg?: string;
};
export declare function clearFirebaseJwksCacheForTest(): void;
export declare function setJwksForceRefreshCooldownForTest(ms: number): void;
export declare function base64UrlToBytes(input: string): Uint8Array;
export declare function sha256Hex(input: string): Promise<string>;
export declare function sha256Base64Url(input: string): Promise<string>;
export declare function timingSafeEqualStr(a: string, b: string): Promise<boolean>;
export declare function verifyFirebaseIdToken(token: string, projectId: string, jwksOverride?: FirebaseJwkEntry[]): Promise<{
    uid: string;
    email?: string;
} | null>;
