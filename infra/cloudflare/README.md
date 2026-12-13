# RTI Cloudflare Infrastructure (Terraform)

This Terraform root provisions and deploys the RTI MCP Server on Cloudflare:

- **Cloudflare D1 (`rti-db`)** — Edge SQLite database for runners, takes, jobs, and continuity profiles
- **Cloudflare R2 (`rti-assets`)** — Object storage for generated media assets
- **Cloudflare Worker (`rti-mcp-worker`)** — Deployed from the exact Wrangler dry-run bundle (`../../worker/dist/worker/index.js`)
- **Custom Domain (`mcp.<your-rti-domain>`)** — Optional Cloudflare Workers custom domain route

## Deployment Workflow

### 1. Build & Test the Worker Bundle Locally

```bash
pnpm --dir worker install
pnpm --dir worker typecheck
pnpm --dir worker test
pnpm --dir worker exec wrangler deploy --dry-run --outdir dist/worker
```

Keep `worker/dist/worker/index.js` unchanged between `terraform plan` and `terraform apply`.

### 2. Configure Credentials & Variables

Create a Cloudflare API token scoped to your target account with:
- **Account → Workers Scripts: Edit**
- **Account → D1: Edit**
- **Account → Workers R2 Storage: Edit**
- **Zone → Workers Routes: Edit** (if binding a custom domain)

Load the token into your shell (never commit it to Git):

```powershell
$env:CLOUDFLARE_API_TOKEN = "<your-scoped-token>"
$env:TF_VAR_rti_api_key = "<your-mcp-bearer-secret>"
```

Copy `terraform.tfvars.example` to `terraform.tfvars` (gitignored) and set your `cloudflare_account_id`, `cloudflare_zone_id`, and `custom_domain_hostname`.

### 3. Plan, Review & Apply

```powershell
cd infra/cloudflare
terraform init
terraform validate
terraform plan -out=worker.tfplan
terraform show worker.tfplan
terraform apply worker.tfplan
```

### 4. Apply the D1 Schema & Smoke-Test

```powershell
# Apply worker/schema.sql to the newly provisioned D1 database
pnpm --dir ../../worker exec wrangler d1 execute rti-db --remote --file=../../worker/schema.sql

# Smoke-test healthz
Invoke-RestMethod "https://<your-custom-domain>/healthz"
```
