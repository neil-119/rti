# Future Model Download Approval Checklist

Before any model download or execution capabilities are enabled in the runner, the following design requirements and policy checks must be implemented and approved:

1. **Trusted Source & Revision Allowlist:**
   - Only allow downloads from trusted, explicitly approved Hugging Face repositories or direct peer registries.
   - Pinned revisions (commit hashes) must be used rather than floating branches (`main`).

2. **License Review and User Acceptance:**
   - Models must have their license status visible in the catalog.
   - Users must explicitly accept the license terms before any transfer initiates.

3. **Content Digest & Signature Verification:**
   - Downloaded binaries must be verified against known, signed cryptographic digests.
   - A failure to verify the digest must immediately purge the downloaded asset.

4. **Disk-space and Bandwidth Quotas:**
   - Pre-flight checks must ensure sufficient disk space before starting a transfer.
   - Bandwidth limits and usage quotas must be configurable per tenant.

5. **Resumable and Cancellable Transfers:**
   - Downloads must support resumption in case of interruption.
   - The user must be able to cancel an active transfer, and the system must gracefully clean up partial state.

6. **Secure Destination Directory:**
   - Model binaries must only be saved into a dedicated, sandboxed cache directory.
   - The runner must reject any arbitrary paths, shell expansions, or symbolic link escapes in the download request.

7. **Malware / Supply-Chain Scanning:**
   - A decision process must be in place regarding whether binaries are scanned (e.g., via ClamAV or similar) before marking them as ready.
   - Pickles (`.pkl` or `.bin`) should ideally be rejected in favor of safer tensor formats (`.safetensors`).

8. **Direct Peer vs. Approved Registry Path:**
   - Establish whether the runner supports direct peer-to-peer transfer via WebRTC Data Channels for local network efficiency versus requiring downloads directly from an approved upstream registry.

9. **Model Execution Sandboxing and Resource Limits:**
   - The runtime executing the models must be properly sandboxed.
   - Strict resource limits (GPU VRAM, CPU memory, execution time timeouts) must be enforced so the runner cannot lock up the host system.
