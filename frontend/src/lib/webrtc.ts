const MAX_PREVIEW_BYTES = 25 * 1024 * 1024;
const MAX_CHUNK_BYTES = 64 * 1024;

type TransferMetadata = {
  transfer_id: string;
  content_type: string;
  byte_length: number;
  sha256: string;
  chunk_size: number;
};

export class PreviewReceiver {
  private pc: RTCPeerConnection;
  private dc: RTCDataChannel | null = null;
  private pendingChunks: ArrayBuffer[] = [];
  private receivedBytes = 0;
  private metadata: TransferMetadata | null = null;
  private verifying = false;

  constructor(
    _signalingRoomId: string,
    private onComplete: (blob: Blob) => void,
    private onError: (err: Error) => void,
  ) {
    this.pc = new RTCPeerConnection({
      iceServers: [{ urls: 'stun:stun.cloudflare.com:3478' }],
    });

    this.pc.ondatachannel = (event) => {
      this.dc = event.channel;
      this.dc.binaryType = 'arraybuffer';
      this.dc.onmessage = (message) => this.handleData(message);
      this.dc.onerror = () => this.fail('DataChannel error');
    };
  }

  private handleData(event: MessageEvent): void {
    if (this.verifying) {
      this.fail('Received data after transfer completion');
      return;
    }
    if (typeof event.data === 'string') {
      this.handleMetadata(event.data);
      return;
    }
    if (!(event.data instanceof ArrayBuffer) || !this.metadata) {
      this.fail('Received binary data before valid metadata');
      return;
    }

    if (event.data.byteLength > this.metadata.chunk_size) {
      this.fail('Received a chunk larger than declared');
      return;
    }
    const nextSize = this.receivedBytes + event.data.byteLength;
    if (nextSize > this.metadata.byte_length) {
      this.fail('Received more bytes than expected');
      return;
    }

    // ArrayBuffer is a valid BlobPart and avoids the SharedArrayBuffer typing
    // ambiguity of generic Uint8Array views. Preview transfers are hard-capped
    // above so this in-memory assembly cannot grow without bound.
    this.pendingChunks.push(event.data.slice(0));
    this.receivedBytes = nextSize;
    if (this.receivedBytes === this.metadata.byte_length) {
      this.verifying = true;
      void this.verifyAndComplete();
    }
  }

  private handleMetadata(raw: string): void {
    if (this.metadata) {
      this.fail('Transfer metadata may only be sent once');
      return;
    }
    try {
      const envelope = JSON.parse(raw) as { type?: unknown; payload?: unknown };
      if (envelope.type !== 'metadata' || !isTransferMetadata(envelope.payload)) {
        throw new Error('invalid metadata');
      }
      if (envelope.payload.byte_length > MAX_PREVIEW_BYTES) {
        throw new Error('preview exceeds 25 MiB limit');
      }
      this.metadata = envelope.payload;
      if (envelope.payload.byte_length === 0) {
        this.verifying = true;
        void this.verifyAndComplete();
      }
    } catch (error) {
      this.fail(error instanceof Error ? error.message : 'Invalid metadata format');
    }
  }

  private async verifyAndComplete(): Promise<void> {
    const metadata = this.metadata;
    if (!metadata) return;
    try {
      const blob = new Blob(this.pendingChunks, { type: metadata.content_type });
      const hashBuffer = await crypto.subtle.digest('SHA-256', await blob.arrayBuffer());
      const hashHex = Array.from(new Uint8Array(hashBuffer), (byte) =>
        byte.toString(16).padStart(2, '0'),
      ).join('');
      if (hashHex !== metadata.sha256.toLowerCase()) {
        throw new Error('SHA-256 mismatch');
      }
      this.pendingChunks = [];
      this.onComplete(blob);
    } catch (error) {
      this.fail(error instanceof Error ? error.message : 'Preview verification failed');
    }
  }

  private fail(message: string): void {
    this.pendingChunks = [];
    this.metadata = null;
    this.receivedBytes = 0;
    this.verifying = false;
    this.onError(new Error(message));
  }

  public close(): void {
    this.pendingChunks = [];
    this.dc?.close();
    this.pc.close();
  }
}

function isTransferMetadata(value: unknown): value is TransferMetadata {
  if (!value || typeof value !== 'object') return false;
  const metadata = value as Partial<TransferMetadata>;
  return (
    typeof metadata.transfer_id === 'string' &&
    /^[A-Za-z0-9._-]{1,128}$/.test(metadata.transfer_id) &&
    typeof metadata.content_type === 'string' &&
    /^[\x21-\x7e]{1,128}$/.test(metadata.content_type) &&
    Number.isSafeInteger(metadata.byte_length) &&
    (metadata.byte_length ?? -1) >= 0 &&
    typeof metadata.sha256 === 'string' &&
    /^[a-fA-F0-9]{64}$/.test(metadata.sha256) &&
    Number.isSafeInteger(metadata.chunk_size) &&
    (metadata.chunk_size ?? 0) > 0 &&
    (metadata.chunk_size ?? 0) <= MAX_CHUNK_BYTES
  );
}
import { PUBLIC_RTI_API_URL } from '$env/static/public';

export class RtiWebRtcClient {
  private pc: RTCPeerConnection;
  private dc: RTCDataChannel | null = null;
  private ws: WebSocket;
  private pendingListAssets: ((assets: any[]) => void) | null = null;
  private pendingListReject: ((err: Error) => void) | null = null;
  
  private pendingDeleteResolve: ((res: boolean) => void) | null = null;
  private pendingDeleteReject: ((err: Error) => void) | null = null;

  private pendingUploadReady: (() => void) | null = null;
  private pendingUploadResolve: ((res: any) => void) | null = null;
  private pendingUploadReject: ((err: Error) => void) | null = null;

  private pendingAssetChunks: ArrayBuffer[] = [];
  private pendingAssetResolve: ((blob: Blob) => void) | null = null;
  private pendingAssetReject: ((err: Error) => void) | null = null;
  private pendingAssetProgress: ((bytes: number) => void) | null = null;
  private iceCandidatesQueue: any[] = [];

  constructor(tenantId: string, userUid: string, private runnerId: string) {
    const baseUrl = PUBLIC_RTI_API_URL || 'http://localhost:8081';
    const wsUrl = baseUrl.replace(/^http/, 'ws') + `/api/v1/signal/ws?room_id=${encodeURIComponent(tenantId)}&peer_id=${encodeURIComponent(userUid)}`;
    
    this.ws = new WebSocket(wsUrl);
    this.pc = new RTCPeerConnection({
      iceServers: [
        { urls: ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'] }
      ],
    });

    this.ws.onmessage = async (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.from_peer && msg.from_peer !== this.runnerId) return;

        const msgType = msg.type || msg.kind;
        const payload = typeof msg.payload === 'string' ? JSON.parse(msg.payload) : msg.payload;

        if (msgType === 'answer') {
          await this.pc.setRemoteDescription(new RTCSessionDescription(payload));
        } else if (msgType === 'ice') {
          await this.pc.addIceCandidate(new RTCIceCandidate(payload));
        }
      } catch (e) {
        console.error('[WebRTC] ws onmessage error:', e);
      }
    };

    this.pc.onicecandidate = (event) => {
      if (event.candidate) {
        const candidateJson = event.candidate.toJSON();
        if (this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({
            target_peer: this.runnerId,
            type: 'ice',
            payload: candidateJson
          }));
        } else {
          this.iceCandidatesQueue.push(candidateJson);
        }
      }
    };

    this.dc = this.pc.createDataChannel('asset_channel');
    this.dc.binaryType = 'arraybuffer';
    this.dc.onmessage = (event) => {
      if (typeof event.data === 'string') {
        try {
          const msg = JSON.parse(event.data);
          if (msg.assets || msg.action === 'asset_list' || Array.isArray(msg)) {
            if (this.pendingListAssets) {
              const list = Array.isArray(msg) ? msg : (msg.assets || []);
              this.pendingListAssets(list);
              this.pendingListAssets = null;
              this.pendingListReject = null;
            }
          } else if (msg.action === 'asset_deleted') {
            if (this.pendingDeleteResolve) {
              this.pendingDeleteResolve(true);
              this.pendingDeleteResolve = null;
              this.pendingDeleteReject = null;
            }
          } else if (msg.action === 'upload_ready') {
            if (this.pendingUploadReady) {
              this.pendingUploadReady();
              this.pendingUploadReady = null;
            }
          } else if (msg.action === 'asset_uploaded') {
            if (this.pendingUploadResolve) {
              this.pendingUploadResolve(msg.asset || true);
              this.pendingUploadResolve = null;
              this.pendingUploadReject = null;
            }
          } else if (msg.action === 'asset_complete' || msg.status === 'eof' || msg.type === 'eof') {
            if (this.pendingAssetResolve) {
              const blob = new Blob(this.pendingAssetChunks, { type: 'video/mp4' });
              this.pendingAssetResolve(blob);
              this.pendingAssetResolve = null;
              this.pendingAssetReject = null;
              this.pendingAssetChunks = [];
            }
          } else if (msg.action === 'error') {
            const err = new Error(msg.message || 'Unknown error');
            if (this.pendingAssetReject) {
              this.pendingAssetReject(err);
              this.pendingAssetResolve = null;
              this.pendingAssetReject = null;
            }
            if (this.pendingListReject) {
              this.pendingListReject(err);
              this.pendingListAssets = null;
              this.pendingListReject = null;
            }
            if (this.pendingDeleteReject) {
              this.pendingDeleteReject(err);
              this.pendingDeleteResolve = null;
              this.pendingDeleteReject = null;
            }
            if (this.pendingUploadReject) {
              this.pendingUploadReject(err);
              this.pendingUploadResolve = null;
              this.pendingUploadReject = null;
            }
          }
        } catch (e) {
          console.error('[WebRTC] Failed to parse WebRTC text message', e);
        }
      } else if (event.data instanceof ArrayBuffer) {
        this.pendingAssetChunks.push(event.data);
        if (this.pendingAssetProgress) {
          const total = this.pendingAssetChunks.reduce((acc, c) => acc + c.byteLength, 0);
          this.pendingAssetProgress(total);
        }
      } else if (event.data instanceof Blob) {
        event.data.arrayBuffer().then(ab => {
          this.pendingAssetChunks.push(ab);
          if (this.pendingAssetProgress) {
            const total = this.pendingAssetChunks.reduce((acc, c) => acc + c.byteLength, 0);
            this.pendingAssetProgress(total);
          }
        });
      }
    };
  }

  async connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        reject(new Error(`WebRTC connect timeout (WS: ${this.ws.readyState}, ICE: ${this.pc.iceConnectionState})`));
      }, 15000);
      
      const onDataChannelOpen = () => {
        clearTimeout(timeout);
        resolve();
      };

      if (this.dc?.readyState === 'open') {
        onDataChannelOpen();
        return;
      }

      if (this.dc) {
        this.dc.onopen = onDataChannelOpen;
        this.dc.onerror = (e) => {
          console.error('[WebRTC] DC error:', e);
          clearTimeout(timeout);
          reject(new Error('DataChannel error'));
        };
      }

      const sendOffer = async () => {
        try {
          const offer = await this.pc.createOffer();
          await this.pc.setLocalDescription(offer);
          this.ws.send(JSON.stringify({
            target_peer: this.runnerId,
            type: 'offer',
            payload: offer
          }));
          
          while (this.iceCandidatesQueue.length > 0) {
            const cand = this.iceCandidatesQueue.shift();
            this.ws.send(JSON.stringify({
              target_peer: this.runnerId,
              type: 'ice',
              payload: cand
            }));
          }
        } catch (err) {
          clearTimeout(timeout);
          reject(err);
        }
      };

      if (this.ws.readyState === WebSocket.OPEN) {
        void sendOffer();
      } else {
        this.ws.addEventListener('open', () => {
          void sendOffer();
        });
        this.ws.addEventListener('error', (e) => {
          clearTimeout(timeout);
          reject(new Error('Signaling WebSocket error'));
        });
      }
    });
  }

  async listAssets(): Promise<any[]> {
    return new Promise((resolve, reject) => {
      this.pendingListAssets = resolve;
      this.pendingListReject = reject;
      
      try {
        this.dc!.send(JSON.stringify({ action: 'list_assets' }));
      } catch (err) {
        reject(err);
      }
    });
  }

  streamAsset(
    id: string,
    callbacks: {
      onChunk?: (chunk: ArrayBuffer, totalReceived: number) => void;
      onComplete?: (blob: Blob) => void;
      onError?: (err: Error) => void;
    }
  ) {
    this.pendingAssetChunks = [];
    this.pendingAssetResolve = (blob) => callbacks.onComplete?.(blob);
    this.pendingAssetReject = (err) => callbacks.onError?.(err);
    this.pendingAssetProgress = (total) => {
      const lastChunk = this.pendingAssetChunks[this.pendingAssetChunks.length - 1];
      if (lastChunk) {
        callbacks.onChunk?.(lastChunk, total);
      }
    };
    
    try {
      this.dc!.send(JSON.stringify({ action: 'get_asset', id }));
    } catch (err) {
      callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  }

  async getAsset(id: string, onProgress?: (bytes: number) => void): Promise<Blob> {
    return new Promise((resolve, reject) => {
      this.pendingAssetChunks = [];
      this.pendingAssetResolve = resolve;
      this.pendingAssetReject = reject;
      this.pendingAssetProgress = onProgress || null;
      
      try {
        this.dc!.send(JSON.stringify({ action: 'get_asset', id }));
      } catch (err) {
        reject(err);
      }
    });
  }

  async deleteAsset(id: string): Promise<boolean> {
    return new Promise((resolve, reject) => {
      this.pendingDeleteResolve = resolve;
      this.pendingDeleteReject = reject;

      try {
        this.dc!.send(JSON.stringify({ action: 'delete_asset', id }));
      } catch (err) {
        reject(err);
      }
    });
  }

  isOpen(): boolean {
    return !!this.dc && this.dc.readyState === 'open';
  }

  async uploadAsset(
    file: File,
    onProgress?: (uploaded: number, total: number) => void
  ): Promise<any> {
    if (!isAllowedMediaFile(file)) {
      throw new Error('Unsupported file format. Only images, videos, and audio files are permitted.');
    }

    const dc = this.dc;
    if (!dc || dc.readyState !== 'open') {
      throw new Error('WebRTC DataChannel is not open. Please reconnect.');
    }

    return new Promise(async (resolve, reject) => {
      this.pendingUploadResolve = resolve;
      this.pendingUploadReject = reject;

      try {
        const readyPromise = new Promise<void>((res, rej) => {
          this.pendingUploadReady = res;
          setTimeout(() => rej(new Error('Runner did not acknowledge upload start in time')), 10000);
        });

        // Step 1: Tell runner to prepare temporary file
        dc.send(
          JSON.stringify({
            action: 'upload_start',
            id: file.name,
            size: file.size,
          })
        );

        // Await runner acknowledgment
        await readyPromise;

        // Step 2: Stream chunks (16KB each for maximum WebRTC SCTP stability)
        const CHUNK_SIZE = 16 * 1024;
        let offset = 0;
        const total = file.size;

        while (offset < total) {
          if (dc.readyState !== 'open') {
            throw new Error('WebRTC connection dropped during upload');
          }

          const slice = file.slice(offset, offset + CHUNK_SIZE);
          const chunkBuffer = await slice.arrayBuffer();

          // Apply backpressure if DataChannel buffer is congested
          while (dc.bufferedAmount > 64 * 1024) {
            if (dc.readyState !== 'open') {
              throw new Error('WebRTC connection dropped during upload');
            }
            await new Promise((r) => setTimeout(r, 10));
          }

          dc.send(chunkBuffer);
          offset += chunkBuffer.byteLength;
          if (onProgress) {
            onProgress(offset, total);
          }

          // Yield to event loop so SCTP buffer transmits cleanly
          await new Promise((r) => setTimeout(r, 2));
        }

        // Wait for buffer to drain
        while (dc.bufferedAmount > 0) {
          if (dc.readyState !== 'open') {
            throw new Error('WebRTC connection dropped while flushing data');
          }
          await new Promise((r) => setTimeout(r, 10));
        }

        // Small pause before sending final upload_finish control message
        await new Promise((r) => setTimeout(r, 30));

        if (dc.readyState !== 'open') {
          throw new Error('WebRTC connection dropped before completing upload');
        }

        // Step 3: Tell runner upload is finished
        dc.send(
          JSON.stringify({
            action: 'upload_finish',
            id: file.name,
          })
        );
      } catch (err) {
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  close() {
    this.pendingAssetChunks = [];
    if (this.dc) {
      this.dc.close();
    }
    this.pc.close();
    this.ws.close();
  }
}

export const ALLOWED_MEDIA_EXTENSIONS = [
  // Video
  '.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v', '.flv', '.wmv', '.ts', '.3gp',
  // Image
  '.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.bmp', '.ico', '.tiff', '.tif', '.avif',
  // Audio
  '.mp3', '.wav', '.ogg', '.flac', '.aac', '.m4a', '.wma', '.opus', '.mka'
];

export function isAllowedMediaFile(file: File): boolean {
  if (file.type && (file.type.startsWith('image/') || file.type.startsWith('video/') || file.type.startsWith('audio/'))) {
    return true;
  }
  const lower = file.name.toLowerCase();
  return ALLOWED_MEDIA_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

