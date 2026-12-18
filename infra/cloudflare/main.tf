locals {
  has_custom_domain = trimspace(var.custom_domain_hostname) != "" && trimspace(var.cloudflare_zone_id) != ""
  public_base_url   = local.has_custom_domain ? "https://${trimspace(var.custom_domain_hostname)}" : ""
  custom_domain_hostnames = trimspace(var.cloudflare_zone_id) != "" ? toset(compact(concat(
    [trimspace(var.custom_domain_hostname)],
    [for h in var.additional_custom_domain_hostnames : trimspace(h)]
  ))) : toset([])

  base_bindings = [
    {
      name = "RTI_DB"
      type = "d1"
      id   = cloudflare_d1_database.rti_db.id
    },
    {
      name        = "RTI_ASSETS"
      type        = "r2_bucket"
      bucket_name = cloudflare_r2_bucket.rti_assets.name
    },
    {
      name       = "RUNNER_HUB"
      type       = "durable_object_namespace"
      class_name = "RunnerHubDO"
    },
    {
      name = "RTI_ALLOW_TEST_AUTH"
      type = "plain_text"
      text = var.allow_test_auth ? "true" : "false"
    },
    {
      name = "RTI_ALLOW_CLOUD_MEDIA_UPLOAD"
      type = "plain_text"
      text = var.allow_cloud_media_upload ? "true" : "false"
    },
    {
      name = "RTI_DAILY_RATE_LIMIT"
      type = "plain_text"
      text = tostring(var.daily_rate_limit)
    }
  ]

  public_url_binding = local.public_base_url != "" ? [
    {
      name = "RTI_PUBLIC_BASE_URL"
      type = "plain_text"
      text = local.public_base_url
    }
  ] : []

  api_key_binding = trimspace(var.rti_api_key) != "" ? [
    {
      name = "RTI_API_KEY"
      type = "secret_text"
      text = var.rti_api_key
    }
  ] : []

  firebase_bindings = trimspace(var.firebase_project_id) != "" ? concat(
    [
      {
        name = "RTI_FIREBASE_PROJECT_ID"
        type = "plain_text"
        text = trimspace(var.firebase_project_id)
      },
      {
        name = "RTI_FIREBASE_AUTH_DOMAIN"
        type = "plain_text"
        text = trimspace(var.firebase_auth_domain) != "" ? trimspace(var.firebase_auth_domain) : "${trimspace(var.firebase_project_id)}.firebaseapp.com"
      }
    ],
    trimspace(var.firebase_api_key) != "" ? [
      {
        name = "RTI_FIREBASE_API_KEY"
        type = "plain_text"
        text = trimspace(var.firebase_api_key)
      }
    ] : []
  ) : []
}

resource "cloudflare_d1_database" "rti_db" {
  account_id = var.cloudflare_account_id
  name       = var.d1_database_name
}

resource "cloudflare_r2_bucket" "rti_assets" {
  account_id = var.cloudflare_account_id
  name       = var.r2_bucket_name
}

resource "cloudflare_workers_script" "rti_mcp" {
  account_id          = var.cloudflare_account_id
  script_name         = var.worker_name
  main_module         = "index.js"
  content_file        = var.worker_bundle_path
  content_sha256      = filesha256(var.worker_bundle_path)
  compatibility_date  = "2025-02-01"
  compatibility_flags = ["nodejs_compat"]

  migrations = {
    new_tag            = "v1-runner-hub"
    new_sqlite_classes = ["RunnerHubDO"]
  }

  assets = {
    directory = abspath(var.website_assets_dir)
    config = {
      headers          = file("${abspath(var.website_assets_dir)}/_headers")
      run_worker_first = ["/healthz", "/mcp", "/api/*", "/.well-known/*", "/oauth/*", "/auth/*", "/login", "/runners/*", "/jobs/*", "/takes/*"]
    }
  }

  bindings = concat(
    local.base_bindings,
    local.public_url_binding,
    local.api_key_binding,
    local.firebase_bindings,
  )

  lifecycle {
    precondition {
      condition     = fileexists(var.worker_bundle_path)
      error_message = "Worker bundle not found. Run `pnpm --dir worker exec wrangler deploy --dry-run --outdir dist/worker` first."
    }
  }
}

resource "cloudflare_workers_custom_domain" "rti_mcp" {
  for_each = local.custom_domain_hostnames

  account_id = var.cloudflare_account_id
  zone_id    = var.cloudflare_zone_id
  hostname   = each.value
  service    = cloudflare_workers_script.rti_mcp.script_name
}

resource "cloudflare_workers_script_subdomain" "rti_mcp" {
  account_id       = var.cloudflare_account_id
  script_name      = cloudflare_workers_script.rti_mcp.script_name
  enabled          = var.enable_workers_dev_subdomain
  previews_enabled = false
}
