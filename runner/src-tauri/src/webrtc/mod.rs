//! WebRTC signaling and peer data-channel media transport.

pub mod client;
pub mod datachannel;
pub mod signaling;

pub use client::{
    upload_file_via_webrtc, P2pRunnerClient, WebRtcDownloadReceipt, WebRtcUploadReceipt,
};
pub use datachannel::{
    get_cache_dir, ActiveUpload, DataChannelHandler, HandlerResponse, ProtocolMessage,
    ReceiverSession, TransferError, TransferMetadata, TransferState, WebRtcTransport,
    MAX_CHANNELS_PER_PEER, MAX_CHUNK_SIZE, MAX_TEXT_SIZE, MAX_TRANSFER_BYTES, UPLOAD_IDLE_TIMEOUT,
};
pub use signaling::{
    start_signaling_loop, start_signaling_loop_with_rpc, start_signaling_loop_with_wakeup,
    SignalMessage,
};
