# Firebase Desktop Login Design

## Overview
This document describes the design and rationale for the Firebase desktop login implementation in the RTI Tauri Runner.

## Authentication Flow
Instead of using a complex OAuth loopback flow or injecting the Firebase JS SDK (which implicitly stores credentials in IndexedDB), the runner uses the Firebase Identity Toolkit REST API. 

When the user enters their email and password in the Tauri frontend, the UI invokes a `login` Rust command. The Rust backend then performs a `signInWithPassword` request to `https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword`. This approach:
- Directly utilizes Firebase's identity model.
- Requires no custom OAuth signing or service accounts.
- Prevents any storage of sensitive ID tokens in the unencrypted WebView localStorage/IndexedDB.

## Secure Storage
The `login` API response contains both an `idToken` and a `refreshToken`.
- **`refreshToken`**: Stored securely using the `keyring` crate, leveraging OS-level secure storage (e.g., Windows Credential Manager, macOS Keychain, Linux Secret Service). This guarantees that credentials are not left in plaintext files.
- **`idToken`**: Kept only in memory within an `Arc<RwLock<AuthState>>`. It is never written to disk or logged.
- The user's active session (`tenant_id` and `runner_id`) is also persisted in `keyring` to maintain state across application restarts.

## Refresh Behavior
The `FirebaseTokenProvider` implements the `TokenProvider` trait, exposing a `fresh_token()` async method.
When `fresh_token()` is called (e.g., prior to any control-plane API request), it checks the in-memory `expires_at` timestamp of the `idToken`. If the token is expired or within 60 seconds of expiring, it uses the securely stored `refreshToken` to make a `grant_type=refresh_token` request to `https://securetoken.googleapis.com/v1/token`. The new `idToken` is cached in memory, and if a new `refreshToken` is issued, the OS keyring is updated.

## Sign-Out Behavior
When the user clicks "Sign Out", the UI invokes the `logout` Rust command. This immediately:
1. Deletes the `refreshToken` and session state from the OS `keyring`.
2. Clears the in-memory `AuthState`.
3. Cancels the active background `CancellationToken`, immediately stopping the HTTP control-plane polling loop. 
This ensures a complete and secure shutdown of authenticated runner activity.

## Deferred Capabilities
The following capabilities are explicitly deferred to upcoming tasks (e.g., WebRTC, model catalog):
- **WebRTC Peer Data Plane**: No signaling or WebRTC data channel establishment is done yet.
- **Model Downloads**: The runner acknowledges jobs but does not download models, generate media, or process generation workloads.
- **Interactive UI Flows**: Multi-tenant selection and UI for new tenant creation (handled automatically or by existing defaults) are deferred or reliant on frontend flows.

