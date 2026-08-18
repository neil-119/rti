# RTI Studio

Project and runner-control workspace for future audio, video, and image generation.

## Overview

RTI Studio is an early-stage workspace for organizing generative-media projects. It currently manages project metadata and a local-runner control plane; model execution and artifact transfer are not complete.

## Features

- **Project Workspace**: A hierarchical workspace (Seasons -> Episodes -> Scenes -> Takes) to organize your generative content.
- **Tenant Management**: Secure, isolated multi-tenant architecture using Firebase JWT authentication and an overarching role-based control plane.
- **Runner Architecture**:
  - The Rust/Tauri runner scaffold includes a bounded, cancellable metadata poll loop.
  - Its poll logic durably records an inbox batch before acknowledging receipt, but the desktop app keeps it inactive until interactive Firebase login is implemented.
- **Model UI**: Model selections are currently UI metadata only. Model download and inference are intentionally disabled.

## Structures and Technology

### Frontend
- **SvelteKit 5**: High-performance, reactive UI powered by Svelte 5 runes.
- **Firebase Auth**: JWT-based session and tenant administration.
- **Mdsvex**: Integrated Markdown documentation rendering directly within the app.

### Backend
- **Rust (Axum)**: High-performance async API server.
- **MongoDB**: Required for production-like startup. Ephemeral in-memory persistence is available only with explicit local test-auth mode.
- **Control-plane only**: The backend does not accept model or asset bytes.

### Runner
- **Tauri / Rust**: Desktop control-plane scaffold with bounded metadata validation and a WebRTC-only data-plane boundary. Interactive Firebase login, inference, and model downloads are not implemented.

## Getting Started

1. **Backend**:
   - Navigate to `backend/`.
   - Setup `.env` using `.env.example`.
   - Run `cargo run`.
2. **Frontend**:
   - Navigate to `frontend/`.
   - Install dependencies using `pnpm install`.
   - Run `pnpm dev`.
3. **Runner**:
   - Navigate to `runner/src-tauri/`.
   - Setup your local environment for Tauri/Rust.
   - Start the runner using `cargo run`.

## Deployment

RTI Studio provides deployment manifests (`deploy/`) for Rancher Desktop / Kubernetes to test the E2E architecture locally using Docker container environments.
