# Future Model Acquisition Approval Checklist

Before any model download logic is enabled in RTI, the following controls and policies must be implemented, reviewed, and approved by the team.

## 1. Allowed Source Registries (Trusted Hosts)
- Downloads must only be permitted from explicitly allowed registries (e.g., `huggingface.co`).
- The allowlist must be strictly validated so redirects cannot bypass the restriction.

## 2. Integrity and Signature Verification
- Every downloaded artifact must have an expected SHA-256 digest provided by the control plane.
- The runner must compute and verify the digest of the downloaded file before considering the download successful or making it available for use.

## 3. Sandboxed Destination Directories
- The runner must save models to a dedicated, restricted directory (e.g., `~/.rti/models`).
- The destination paths must be constructed deterministically by the runner. No path traversal (e.g., `../` or absolute paths) from control-plane messages can be accepted.

## 4. Quotas and Resource Constraints
- **Disk Space**: The runner must check for sufficient free disk space before initiating a download and halt if limits are breached.
- **Bandwidth**: Background transfers should optionally implement rate limiting to avoid disrupting other peer-to-peer data plane traffic or user network activity.

## 5. Resumable and Cancellable Transfers
- Model downloads are large (often gigabytes). The transfer mechanism must support HTTP range requests to resume broken downloads.
- A user must be able to cancel an active download from the frontend, and the runner must promptly terminate the connection and clean up partial files if necessary.

## 6. License and Usage Agreements
- Before requesting a download, the user must be presented with the model's specific license terms.
- The control plane must record the user's acceptance of these terms before queuing the download job for the runner.

## 7. Sandbox Execution Policies
- Once downloaded, the model execution (inference) must run in a sandboxed environment with strict resource limits (CPU/VRAM capping) to prevent it from destabilizing the runner machine.
- Local execution should have no ambient network privileges.

## 8. Malware and Supply-Chain Scanning
- Consider implementing a mechanism to scan downloaded weights (especially formats like `pickle` which are known to be unsafe compared to `safetensors`).
- Only `safetensors` or similarly safe formats should be permitted for download.
