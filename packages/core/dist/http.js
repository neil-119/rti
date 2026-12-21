const CONTENT_TYPE_BY_EXT = {
    '.mp4': 'video/mp4',
    '.webm': 'video/webm',
    '.wav': 'audio/wav',
    '.mp3': 'audio/mpeg',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.json': 'application/json; charset=utf-8',
    '.txt': 'text/plain; charset=utf-8'
};
export function contentTypeForAsset(filename) {
    const dot = filename.lastIndexOf('.');
    if (dot < 0)
        return 'application/octet-stream';
    return CONTENT_TYPE_BY_EXT[filename.slice(dot).toLowerCase()] || 'application/octet-stream';
}
export function safeDecodeSegment(raw) {
    try {
        return decodeURIComponent(raw);
    }
    catch {
        return null;
    }
}
export function parseByteRange(rangeHeader, totalSize) {
    if (!rangeHeader)
        return null;
    if (!rangeHeader.startsWith('bytes='))
        return 'unsatisfiable';
    const spec = rangeHeader.slice('bytes='.length).trim();
    if (!spec || spec.includes(','))
        return 'unsatisfiable';
    const dashIdx = spec.indexOf('-');
    if (dashIdx < 0)
        return 'unsatisfiable';
    const startRaw = spec.slice(0, dashIdx).trim();
    const endRaw = spec.slice(dashIdx + 1).trim();
    let start;
    let end;
    if (startRaw === '') {
        if (!/^\d+$/.test(endRaw))
            return 'unsatisfiable';
        const suffixLen = Number.parseInt(endRaw, 10);
        if (!Number.isFinite(suffixLen) || suffixLen <= 0 || totalSize <= 0)
            return 'unsatisfiable';
        start = Math.max(0, totalSize - suffixLen);
        end = totalSize - 1;
    }
    else {
        if (!/^\d+$/.test(startRaw) || (endRaw !== '' && !/^\d+$/.test(endRaw)))
            return 'unsatisfiable';
        start = Number.parseInt(startRaw, 10);
        end = endRaw === '' ? totalSize - 1 : Number.parseInt(endRaw, 10);
    }
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= totalSize || start > end) {
        return 'unsatisfiable';
    }
    end = Math.min(end, totalSize - 1);
    return { offset: start, length: end - start + 1, start, end };
}
export function getRequestBaseUrl(req, publicBaseUrl) {
    if (publicBaseUrl && publicBaseUrl.trim()) {
        return publicBaseUrl.trim().replace(/\/+$/, '');
    }
    const url = new URL(req.url);
    const proto = req.headers.get('x-forwarded-proto') || url.protocol.replace(/:$/, '');
    const host = req.headers.get('x-forwarded-host') || req.headers.get('host') || url.host;
    return `${proto}://${host}`;
}
export async function readJsonObject(req, maxBytes = 256 * 1024, options = {}) {
    const contentLength = Number(req.headers.get('content-length') || 0);
    if (Number.isFinite(contentLength) && contentLength > maxBytes) {
        return { ok: false, status: 413, error: `Request body exceeds maximum size (${maxBytes} bytes)` };
    }
    let text = '';
    if (req.body) {
        const reader = req.body.getReader();
        const chunks = [];
        let totalBytes = 0;
        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done)
                    break;
                if (!value)
                    continue;
                totalBytes += value.byteLength;
                if (totalBytes > maxBytes) {
                    await reader.cancel().catch(() => { });
                    return { ok: false, status: 413, error: `Request body exceeds maximum size (${maxBytes} bytes)` };
                }
                chunks.push(value);
            }
        }
        finally {
            reader.releaseLock();
        }
        const merged = new Uint8Array(totalBytes);
        let offset = 0;
        for (const chunk of chunks) {
            merged.set(chunk, offset);
            offset += chunk.byteLength;
        }
        text = new TextDecoder().decode(merged);
    }
    else {
        text = await req.text();
        const byteLen = new TextEncoder().encode(text).byteLength;
        if (byteLen > maxBytes) {
            return { ok: false, status: 413, error: `Request body exceeds maximum size (${maxBytes} bytes)` };
        }
    }
    if (!text.trim()) {
        if (options.allowEmpty) {
            return { ok: true, data: {} };
        }
        return { ok: false, status: 400, error: 'Request JSON body is required' };
    }
    try {
        const parsed = JSON.parse(text);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
            return { ok: false, status: 400, error: 'Request JSON body must be an object' };
        }
        return { ok: true, data: parsed };
    }
    catch {
        return { ok: false, status: 400, error: 'Invalid JSON body' };
    }
}
