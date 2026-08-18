// In-cluster E2E for the deployed RTI backend. Uses only the Node 22 native
// fetch API (no dependencies). Never generates content: it exercises the
// control-plane metadata API with local-only test auth (RTI_ALLOW_TEST_AUTH).
const API = process.env.RTI_E2E_API_URL || 'http://rti-backend:8080';
const FRONTEND = process.env.RTI_E2E_FRONTEND_URL || 'http://rti-frontend';
const UID = 'e2e-user@local';

let failures = 0;

function check(name, ok, detail) {
  if (ok) {
    console.log(`PASS  ${name}`);
  } else {
    failures += 1;
    console.error(`FAIL  ${name}${detail ? ` (${detail})` : ''}`);
  }
}

async function req(path, { method = 'GET', token, body, tenantId } = {}) {
  const headers = {};
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (tenantId) {
    headers['X-RTI-Tenant-Id'] = tenantId;
  }
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  const res = await fetch(API + path, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let data = null;
  try {
    data = JSON.parse(text);
  } catch {
    data = null;
  }
  return { status: res.status, data, text };
}

function expectStatus(name, res, expected) {
  check(name, res.status === expected, `got HTTP ${res.status}, expected ${expected}`);
}

async function main() {
  const frontend = await fetch(FRONTEND);
  check('frontend reachable', frontend.status === 200, `got HTTP ${frontend.status}, expected 200`);
  check('frontend serves HTML', (frontend.headers.get('content-type') || '').includes('text/html'));

  const health = await req('/healthz');
  expectStatus('backend /healthz reachable', health, 200);

  // --- bootstrap tenants ---
  const tenantA_res = await req('/auth/tenants', { method: 'POST', token: `mock:${UID}`, body: { name: 'Tenant A' } });
  expectStatus('bootstrap tenant A', tenantA_res, 200);
  const TENANT_A = tenantA_res.data ? tenantA_res.data.id : 'e2e-tenant-a';
  
  const tenantB_res = await req('/auth/tenants', { method: 'POST', token: `mock2:${UID}`, body: { name: 'Tenant B' } });
  expectStatus('bootstrap tenant B', tenantB_res, 200);
  const TENANT_B = tenantB_res.data ? tenantB_res.data.id : 'e2e-tenant-b';

  const TOK_A = `ignored:${UID}`;
  const TOK_B = `ignored2:${UID}`;

  // --- tenant A hierarchy creation ---
  const team = await req('/teams', { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { name: 'E2E Team' } });
  expectStatus('create team', team, 201);
  const teamId = team.data ? team.data.id : null;
  check('create team returned id', !!teamId, team.text);

  const project = await req('/projects', { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { team_id: teamId, name: 'E2E Project' } });
  expectStatus('create project', project, 201);
  const projectId = project.data ? project.data.id : null;

  const season = await req('/seasons', { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { project_id: projectId, number: 1, name: 'E2E Season' } });
  expectStatus('create season', season, 201);
  const seasonId = season.data ? season.data.id : null;

  const episode = await req('/episodes', { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { season_id: seasonId, number: 1, name: 'E2E Episode' } });
  expectStatus('create episode', episode, 201);
  const episodeId = episode.data ? episode.data.id : null;

  const scene = await req('/scenes', { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { episode_id: episodeId, number: 1, name: 'E2E Scene' } });
  expectStatus('create scene', scene, 201);
  const sceneId = scene.data ? scene.data.id : null;

  // --- runner register + list ---
  const runner = await req('/runners/register', { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { name: 'e2e-runner' } });
  expectStatus('register runner', runner, 201);
  const runnerId = runner.data ? runner.data.runner?.id : null;
  check('register runner returned id', !!runnerId, runner.text);
  console.log(`INFO  runner_id=${runnerId}`);

  const runners = await req('/runners', { token: TOK_A, tenantId: TENANT_A });
  expectStatus('list runners', runners, 200);
  check('runner appears in list', Array.isArray(runners.data) && runners.data.some((r) => r.id === runnerId));

  // --- take queued (queues a take.ingest job for the active runner) ---
  const take = await req('/takes', { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { scene_id: sceneId, take_number: 1 } });
  expectStatus('create take', take, 201);
  const takeId = take.data ? take.data.id : null;
  const jobId = take.data ? take.data.job_id : null;
  console.log(`INFO  take_id=${takeId} job_id=${jobId}`);
  check('take starts queued', take.data && take.data.status === 'queued', take.text);
  check('take queued a job', !!jobId, take.text);

  // --- inbox receives the queued job ---
  const inbox = await req(`/runners/${runnerId}/inbox?timeout_ms=3000`, { token: TOK_A, tenantId: TENANT_A });
  expectStatus('runner inbox', inbox, 200);
  const gotJob =
    Array.isArray(inbox.data && inbox.data.jobs) &&
    inbox.data.jobs.some((j) => j.id === jobId && j.job_type === 'take.ingest');
  check('inbox received the take job', gotJob, inbox.text);

  // --- ack once: job received, take stays queued ---
  const ack = await req(`/runners/${runnerId}/ack`, { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { job_ids: [jobId], message_ids: [] } });
  expectStatus('ack job', ack, 200);
  check('ack counted the job', (ack.data && ack.data.jobs_acked) >= 1, ack.text);

  const takeAfter = await req(`/takes/${takeId}`, { token: TOK_A, tenantId: TENANT_A });
  expectStatus('get take after ack', takeAfter, 200);
  check('take still queued after ack', takeAfter.data && takeAfter.data.status === 'queued', takeAfter.text);
  check('take job received after ack', takeAfter.data && takeAfter.data.job_status === 'received', takeAfter.text);

  // --- repeated ack is safe and leaves state unchanged ---
  const ack2 = await req(`/runners/${runnerId}/ack`, { method: 'POST', token: TOK_A, tenantId: TENANT_A, body: { job_ids: [jobId], message_ids: [] } });
  expectStatus('repeated ack job', ack2, 200);
  const takeAfter2 = await req(`/takes/${takeId}`, { token: TOK_A, tenantId: TENANT_A });
  check('take still queued after repeated ack', takeAfter2.data && takeAfter2.data.status === 'queued', takeAfter2.text);
  check('take job still received after repeated ack', takeAfter2.data && takeAfter2.data.job_status === 'received', takeAfter2.text);

  // --- cross-tenant runner endpoint rejection (tenant B cannot reach tenant A runner) ---
  const crossInbox = await req(`/runners/${runnerId}/inbox?timeout_ms=0`, { token: TOK_B, tenantId: TENANT_B });
  expectStatus('cross-tenant runner inbox rejected', crossInbox, 404);
  const crossAck = await req(`/runners/${runnerId}/ack`, {
    method: 'POST',
    token: TOK_B,
    tenantId: TENANT_B,
    body: { job_ids: [jobId], message_ids: [] },
  });
  expectStatus('cross-tenant runner ack rejected', crossAck, 404);

  if (failures > 0) {
    console.error(`E2E FAILED with ${failures} failed assertion(s).`);
    process.exitCode = 1;
  } else {
    console.log('E2E PASSED: hierarchy, runner, queue, ack, and cross-tenant isolation verified.');
  }
}

main().catch((err) => {
  console.error(`E2E ERROR: ${err && err.stack ? err.stack : err}`);
  process.exitCode = 1;
});
