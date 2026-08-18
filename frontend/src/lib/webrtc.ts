export class PreviewReceiver {
  private pc: RTCPeerConnection;
  private dc: RTCDataChannel | null = null;
  private pendingChunks: Uint8Array[] = [];
  private receivedBytes = 0;
  private expectedSize = 0;
  private expectedHash = '';

  constructor(private signalingRoomId: string, private onComplete: (blob: Blob) => void, private onError: (err: Error) => void) {
    this.pc = new RTCPeerConnection({
      iceServers: [{ urls: 'stun:stun.cloudflare.com:3478' }]
    });

    this.pc.ondatachannel = (event) => {
      this.dc = event.channel;
      this.dc.binaryType = 'arraybuffer';
      this.dc.onmessage = this.handleData.bind(this);
      this.dc.onerror = () => this.onError(new Error('DataChannel error'));
    };
  }

  private handleData(event: MessageEvent) {
    if (typeof event.data === 'string') {
      try {
        const metadata = JSON.parse(event.data);
        if (metadata.type === 'metadata') {
          this.expectedSize = metadata.size;
          this.expectedHash = metadata.sha256;
          this.pendingChunks = [];
          this.receivedBytes = 0;
        }
      } catch (e) {
        this.onError(new Error('Invalid metadata format'));
      }
    } else if (event.data instanceof ArrayBuffer) {
      const chunk = new Uint8Array(event.data);
      this.pendingChunks.push(chunk);
      this.receivedBytes += chunk.byteLength;

      if (this.receivedBytes === this.expectedSize) {
        this.verifyAndComplete();
      } else if (this.receivedBytes > this.expectedSize) {
        this.onError(new Error('Received more bytes than expected'));
      }
    }
  }

  private async verifyAndComplete() {
    const blob = new Blob(this.pendingChunks);
    const arrayBuffer = await blob.arrayBuffer();
    const hashBuffer = await crypto.subtle.digest('SHA-256', arrayBuffer);
    const hashArray = Array.from(new Uint8Array(hashBuffer));
    const hashHex = hashArray.map(b => b.toString(16).padStart(2, '0')).join('');

    if (hashHex === this.expectedHash) {
      this.onComplete(blob);
    } else {
      this.onError(new Error('SHA-256 mismatch'));
    }
  }

  public close() {
    this.dc?.close();
    this.pc.close();
  }
}
