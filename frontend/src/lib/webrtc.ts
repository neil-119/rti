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
