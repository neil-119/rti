import { describe, it, expect, vi, beforeEach } from 'vitest';
import { RtiWebRtcClient, PreviewReceiver } from './webrtc';

vi.mock('$lib/api/rti', () => ({
  createRtiApiClient: () => ({
    createSignalTicket: vi.fn(async () => ({ ticket: 'mock-ticket-123' })),
  }),
  validateApiUrl: (url: string) => url || 'http://localhost:8081',
}));

vi.mock('$env/static/public', () => ({
  PUBLIC_RTI_API_URL: 'http://localhost:8081',
}));

class MockRTCDataChannel {
  readyState = 'connecting';
  binaryType = 'arraybuffer';
  bufferedAmount = 0;
  onopen: any = null;
  onclose: any = null;
  onerror: any = null;
  onmessage: any = null;
  send = vi.fn();
  close = vi.fn(() => {
    this.readyState = 'closed';
  });
}

class MockRTCPeerConnection {
  iceConnectionState = 'connected';
  connectionState = 'connected';
  onicecandidate: any = null;
  ondatachannel: any = null;
  onconnectionstatechange: any = null;
  latestDc: MockRTCDataChannel | null = null;
  createDataChannel = vi.fn(() => {
    const dc = new MockRTCDataChannel();
    this.latestDc = dc;
    return dc;
  });
  createOffer = vi.fn(async () => ({ type: 'offer', sdp: 'mock-sdp' }));
  setLocalDescription = vi.fn(async () => {});
  setRemoteDescription = vi.fn(async () => {});
  addIceCandidate = vi.fn(async () => {});
  close = vi.fn(() => {
    this.connectionState = 'closed';
  });
}

let latestMockWs: MockWebSocket | null = null;

class MockWebSocket {
  static OPEN = 1;
  static CLOSED = 3;
  readyState = MockWebSocket.OPEN;
  url: string;
  onopen: any = null;
  onclose: any = null;
  onerror: any = null;
  onmessage: any = null;
  send = vi.fn();
  close = vi.fn(() => {
    this.readyState = MockWebSocket.CLOSED;
  });
  private listeners: Record<string, Function[]> = {};

  constructor(url: string) {
    this.url = url;
    latestMockWs = this;
  }

  addEventListener(type: string, listener: Function) {
    this.listeners[type] = this.listeners[type] || [];
    this.listeners[type].push(listener);
  }

  removeEventListener(type: string, listener: Function) {
    if (this.listeners[type]) {
      this.listeners[type] = this.listeners[type].filter((l) => l !== listener);
    }
  }

  dispatchEvent(event: { type: string }) {
    if (this.listeners[event.type]) {
      this.listeners[event.type].forEach((l) => l(event));
    }
  }
}

(globalThis as any).RTCPeerConnection = MockRTCPeerConnection;
(globalThis as any).RTCDataChannel = MockRTCDataChannel;
(globalThis as any).WebSocket = MockWebSocket;

describe('PreviewReceiver', () => {
  it('instantiates and closes without error', () => {
    const onComplete = vi.fn();
    const onError = vi.fn();
    const receiver = new PreviewReceiver('room-1', onComplete, onError);
    expect(receiver).toBeDefined();
    receiver.close();
  });
});

describe('RtiWebRtcClient lifecycle and cleanup', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    latestMockWs = null;
  });

  it('rejects pending operations and cleans up state when closed directly', async () => {
    const client = new RtiWebRtcClient('tenant-1', 'user-1', 'runner-1');

    // Start a pending asset operation
    const listPromise = client.listAssets();

    // Trigger close
    client.close('Connection manually terminated');

    // Assert that the pending promise rejects with the closure reason
    await expect(listPromise).rejects.toThrow('Connection manually terminated');

    // Subsequent operation should also fail cleanly
    await expect(client.deleteAsset('file.mp4')).rejects.toThrow();
  });

  it('cleans up pending asset stream callbacks when closed', async () => {
    const client = new RtiWebRtcClient('tenant-1', 'user-1', 'runner-1');

    const onError = vi.fn();
    const onComplete = vi.fn();

    client.streamAsset('asset-123', {
      onError,
      onComplete,
    });

    client.close('Aborted by user');

    expect(onError).toHaveBeenCalledWith(expect.any(Error));
    expect(onError.mock.calls[0][0].message).toBe('Aborted by user');
    expect(onComplete).not.toHaveBeenCalled();
  });

  it('handles event-driven teardown on ws.onclose during pending operations', async () => {
    const client = new RtiWebRtcClient('tenant-1', 'user-1', 'runner-1');
    const pc = (client as any).pc as MockRTCPeerConnection;
    const dc = (client as any).dc as MockRTCDataChannel;

    // Connect establishing WS and DataChannel
    const connectPromise = client.connect();
    // Allow microtasks for ticket fetch and WS construction
    await Promise.resolve();
    await Promise.resolve();

    expect(latestMockWs).toBeDefined();
    const ws = latestMockWs!;

    // Open data channel
    dc.readyState = 'open';
    dc.onopen?.();
    await connectPromise;

    // Start pending listAssets operation
    const listPromise = client.listAssets();

    // Dispatch ws.onclose event
    ws.onclose?.();

    // Pending operation promise rejects with the teardown reason
    await expect(listPromise).rejects.toThrow('Signaling WebSocket closed');

    // Peer connection and datachannel are closed
    expect(pc.close).toHaveBeenCalled();
    expect(dc.close).toHaveBeenCalled();

    // Handlers are detached and references cleaned up
    expect((client as any).dc).toBeNull();
    expect((client as any).ws).toBeNull();
    expect(pc.onicecandidate).toBeNull();
    expect(pc.ondatachannel).toBeNull();
    expect(pc.onconnectionstatechange).toBeNull();
  });

  it('handles event-driven teardown on ws.onerror during pending operations', async () => {
    const client = new RtiWebRtcClient('tenant-1', 'user-1', 'runner-1');
    const pc = (client as any).pc as MockRTCPeerConnection;
    const dc = (client as any).dc as MockRTCDataChannel;

    const connectPromise = client.connect();
    await Promise.resolve();
    await Promise.resolve();

    expect(latestMockWs).toBeDefined();
    const ws = latestMockWs!;

    dc.readyState = 'open';
    dc.onopen?.();
    await connectPromise;

    const listPromise = client.listAssets();

    // Dispatch ws.onerror event
    ws.onerror?.();

    await expect(listPromise).rejects.toThrow('Signaling WebSocket error');
    expect(pc.close).toHaveBeenCalled();
    expect(dc.close).toHaveBeenCalled();
    expect((client as any).dc).toBeNull();
    expect((client as any).ws).toBeNull();
  });
});
