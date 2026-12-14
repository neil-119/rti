variable "cloudflare_account_id" {
  description = "Cloudflare Account ID where RTI resources will be created."
  type        = string
}

variable "cloudflare_zone_id" {
  description = "Optional Cloudflare Zone ID for binding a custom domain (leave empty to skip custom domain)."
  type        = string
  default     = ""
}

variable "custom_domain_hostname" {
  description = "Optional primary custom hostname for the RTI MCP Worker (e.g. mcp.rti.ai)."
  type        = string
  default     = ""
}

variable "additional_custom_domain_hostnames" {
  description = "Optional additional custom hostnames to bind to the same Worker (e.g. [\"rti.ai\", \"www.rti.ai\"])."
  type        = list(string)
  default     = []
}

variable "worker_name" {
  description = "Cloudflare Worker script name."
  type        = string
  default     = "rti-mcp-worker"
}

variable "d1_database_name" {
  description = "Cloudflare D1 SQLite database name for RTI control-plane state."
  type        = string
  default     = "rti-db"
}

variable "r2_bucket_name" {
  description = "Cloudflare R2 bucket name for RTI media assets."
  type        = string
  default     = "rti-assets"
}

variable "worker_bundle_path" {
  description = "Path to the Wrangler dry-run Worker bundle (produced via `wrangler deploy --dry-run --outdir dist/worker`)."
  type        = string
  default     = "../../worker/dist/worker/index.js"
}

variable "website_assets_dir" {
  description = "Path to the rti.ai static website directory bundled as Workers Static Assets."
  type        = string
  default     = "../../website"
}

variable "rti_api_key" {
  description = "Optional Bearer API key secret required by the MCP Worker (set via TF_VAR_rti_api_key or secret manager)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "allow_test_auth" {
  description = "Allow test auth tokens (must remain false in production)."
  type        = bool
  default     = false
}

variable "allow_cloud_media_upload" {
  description = "Allow PUT /assets/* uploads to R2 (keep false on community cloud MCP so media stays on LAN and R2 stays $0)."
  type        = bool
  default     = false
}

variable "daily_rate_limit" {
  description = "Per-user daily MCP request cap (protects against runaway bills on the community cloud tier)."
  type        = number
  default     = 1000
}

variable "enable_workers_dev_subdomain" {
  description = "Expose the Worker on *.workers.dev (recommended false once a custom domain is active)."
  type        = bool
  default     = false
}

variable "firebase_project_id" {
  description = "Firebase project ID shared by rti.ai web auth and RTI runners."
  type        = string
  default     = ""
}

variable "firebase_auth_domain" {
  description = "Firebase auth domain (defaults to <firebase_project_id>.firebaseapp.com if empty)."
  type        = string
  default     = ""
}

variable "firebase_api_key" {
  description = "Firebase Web API key for rti.ai sign-up/sign-in (supply via terraform.tfvars or TF_VAR_firebase_api_key)."
  type        = string
  default     = ""
  sensitive   = true
}
