output "worker_name" {
  description = "Deployed Cloudflare Worker script name."
  value       = cloudflare_workers_script.rti_mcp.script_name
}

output "d1_database_id" {
  description = "Cloudflare D1 database ID (use with `wrangler d1 execute` to apply schema.sql)."
  value       = cloudflare_d1_database.rti_db.id
}

output "r2_bucket_name" {
  description = "Cloudflare R2 bucket name for RTI assets."
  value       = cloudflare_r2_bucket.rti_assets.name
}

output "mcp_endpoint_url" {
  description = "Public MCP endpoint URL when a custom domain is configured."
  value       = local.has_custom_domain ? "https://${trimspace(var.custom_domain_hostname)}/mcp" : null
}

output "custom_domains" {
  description = "Bound custom hostnames for the RTI Worker."
  value       = sort(tolist(local.custom_domain_hostnames))
}
