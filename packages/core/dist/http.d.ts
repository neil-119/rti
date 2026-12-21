export declare function contentTypeForAsset(filename: string): string;
export declare function safeDecodeSegment(raw: string): string | null;
export interface ParsedByteRange {
    offset: number;
    length: number;
    start: number;
    end: number;
}
export declare function parseByteRange(rangeHeader: string | null | undefined, totalSize: number): ParsedByteRange | 'unsatisfiable' | null;
export declare function getRequestBaseUrl(req: Request, publicBaseUrl?: string): string;
export declare function readJsonObject(req: Request, maxBytes?: number, options?: {
    allowEmpty?: boolean;
}): Promise<{
    ok: true;
    data: Record<string, unknown>;
} | {
    ok: false;
    status: 400 | 413;
    error: string;
}>;
