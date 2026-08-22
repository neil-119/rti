# RTI Studio

Project and runner-control workspace for future audio, video, and image generation.

## Overview

RTI Studio is an early-stage workspace for organizing generative-media projects. It provides a secure, multi-tenant control plane in the cloud (backend), a reactive web frontend, and native desktop runners for executing workloads.

## Features

- **Project Workspace**: A hierarchical workspace (Seasons -> Episodes -> Scenes -> Takes) to organize your generative content.
- **Tenant Management**: Secure, isolated multi-tenant architecture using Firebase JWT authentication and an overarching role-based control plane.
- **WebRTC Data Plane**: 
  - Assets stream directly from the Desktop Runner to the browser frontend via WebRTC data channels.
  - The backend only serves as a WebSocket signaling server, meaning media bytes never proxy through or persist in the cloud.
- **Runner Architecture**:
  - A secure Rust/Tauri runner featuring Firebase interactive login, an isolated AppData storage enclave, and a bounded, cancellable metadata poll loop.
  - Seamlessly integrates with the backend via WebSocket signaling and streams generated assets directly to the frontend.
- **Model UI**: Model selections provide detailed metadata. Model download and inference logic is stubbed for future expansion.

## Structures and Technology

### Frontend
- **SvelteKit 5**: High-performance, reactive UI powered by Svelte 5 runes.
- **Firebase Auth**: JWT-based session and tenant administration.
- **Mdsvex**: Integrated Markdown documentation rendering directly within the app (/docs).
- **Browser WebRTC**: Native RTCPeerConnection for streaming large media chunks directly into <video>/<img> tags.

### Backend
- **Rust (Axum)**: High-performance async API server.
- **WebSockets**: Real-time broadcast signaling for WebRTC peer discovery (	okio::sync::broadcast).
- **MongoDB**: Ephemeral in-memory persistence used in local-auth mode via Rancher deployment.
- **Control-plane only**: The backend only routes JSON signaling payloads and metadata; it does not process or accept model or asset bytes.

### Runner
- **Tauri / Rust**: Secure Desktop application acting as the compute/storage worker.
- **Firebase Desktop Login**: Implements native REST-based Firebase authentication using the keyring crate for secure OS-level credential persistence.
- **WebRTC Native**: Uses the Rust webrtc crate to negotiate peer connections, parse RPC commands on data channels, and stream chunked bytes from the isolated local enclave.

## Getting Started

### Local Cluster Deployment (Recommended)
RTI Studio provides deployment manifests to easily deploy and test the E2E architecture locally using Rancher Desktop.

1. **Build and Deploy**:
   `ps1
   .\scripts\deploy-rancher.ps1 Build
   .\scripts\deploy-rancher.ps1 Deploy
   `
2. **Access the Application**:
   - Navigate to http://localhost:8080 to access the Svelte frontend.
   - The Axum Backend API is hosted on http://localhost:8081.

### Desktop Runner
To launch the Tauri Desktop Runner locally, use the provided helper script. It will automatically resolve Windows GNU compilation toolchain paths (MSYS2) and launch the application.

`ps1
.\scripts\run-tauri.ps1
`

Once running, set your "Runner Name", log in, and navigate to the Assets page on the web dashboard to establish the WebRTC stream.
