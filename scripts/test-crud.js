const API = process.env.RTI_E2E_API_URL || 'http://localhost:8081';
const FIREBASE_API_KEY = "AIzaSyC2p-g2XzY3Uo6fVWzWKWyMLWjUMJ-kKuk";

let failures = 0;

function check(name, ok, detail) {
  if (ok) {
    console.log(`PASS  ${name}`);
  } else {
    failures += 1;
    console.error(`FAIL  ${name}${detail ? ` (${detail})` : ''}`);
  }
}

async function req(path, { method = 'GET', token, body, tenantId, isMultipart = false } = {}) {
  const headers = {};
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (tenantId) {
    headers['X-RTI-Tenant-Id'] = tenantId;
  }
  
  let fetchBody = undefined;
  if (body !== undefined) {
    if (isMultipart) {
      fetchBody = body; // let fetch set the correct multipart boundary
    } else {
      headers['Content-Type'] = 'application/json';
      fetchBody = JSON.stringify(body);
    }
  }

  const res = await fetch(API + path, {
    method,
    headers,
    body: fetchBody,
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
  check(name, res.status === expected, `got HTTP ${res.status}, expected ${expected} (body: ${res.text})`);
}

async function main() {
  console.log("Authenticating with Firebase...");
  const authRes = await fetch(`https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=${FIREBASE_API_KEY}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email: "neilrao42+dev@gmail.com", password: "password123", returnSecureToken: true })
  });
  
  if (!authRes.ok) {
    const errorText = await authRes.text();
    console.error("Firebase auth failed:", errorText);
    process.exit(1);
  }
  
  const authData = await authRes.json();
  const token = authData.idToken;
  console.log("Got Firebase ID Token");

  // Get session
  let session = await req('/auth/session', { token });
  expectStatus('fetch session', session, 200);

  let tenantId;
  if (!session.data || !session.data.tenants || session.data.tenants.length === 0) {
    console.log("No tenants found, bootstrapping tenant...");
    const tenantRes = await req('/auth/tenants', { method: 'POST', token, body: { name: 'Neil Dev Studio' } });
    expectStatus('bootstrap tenant', tenantRes, 200);
    tenantId = tenantRes.data.id;
  } else {
    tenantId = session.data.tenants[0].id;
    console.log(`Found existing tenant: ${tenantId}`);
  }

  // Create a team
  const team = await req('/teams', { method: 'POST', token, tenantId, body: { name: 'E2E Team' } });
  expectStatus('create team', team, 201);
  const teamId = team.data.id;

  // Create project (should bootstrap Season 1 > Episode 1 > Scene 1)
  const project = await req('/projects', { method: 'POST', token, tenantId, body: { team_id: teamId, name: 'E2E Project' } });
  expectStatus('create project', project, 201);
  const projectId = project.data.id;

  // List seasons
  const seasons = await req(`/seasons?project_id=${projectId}`, { token, tenantId });
  expectStatus('list seasons', seasons, 200);
  check('project was bootstrapped with season 1', seasons.data.length >= 1 && seasons.data[0].number === 1);
  const seasonId = seasons.data[0].id;

  // List episodes
  const episodes = await req(`/episodes?season_id=${seasonId}`, { token, tenantId });
  expectStatus('list episodes', episodes, 200);
  check('project was bootstrapped with episode 1', episodes.data.length >= 1 && episodes.data[0].number === 1);
  const episodeId = episodes.data[0].id;

  // List scenes
  const scenes = await req(`/scenes?episode_id=${episodeId}`, { token, tenantId });
  expectStatus('list scenes', scenes, 200);
  check('project was bootstrapped with scene 1', scenes.data.length >= 1 && scenes.data[0].number === 1);
  const sceneId = scenes.data[0].id;

  // Create a new take
  const take = await req('/takes', { method: 'POST', token, tenantId, body: { scene_id: sceneId, take_number: 1 } });
  expectStatus('create take', take, 201);
  const takeId = take.data.id;

  // Upload an asset
  const formData = new FormData();
  formData.append('file', new Blob(['fake image data'], { type: 'image/png' }), 'test.png');
  const upload = await req('/assets', { method: 'POST', token, tenantId, body: formData, isMultipart: true });
  expectStatus('upload asset', upload, 200);
  const imageUrl = upload.data.urls && upload.data.urls.length > 0 ? upload.data.urls[0] : null;
  check('asset returned url', !!imageUrl);

  // Update take with new image
  const updateTake = await req(`/takes/${takeId}`, { method: 'PATCH', token, tenantId, body: { image: imageUrl, duration: '00:10' } });
  expectStatus('update take', updateTake, 200);
  check('take image was updated', updateTake.data.image === imageUrl);
  check('take duration was updated', updateTake.data.duration === '00:10');

  // Verify list endpoints
  const takesList = await req(`/takes?scene_id=${sceneId}`, { token, tenantId });
  expectStatus('list takes', takesList, 200);
  check('take is in list', takesList.data.some(t => t.id === takeId));

  if (failures > 0) {
    console.error(`E2E FAILED with ${failures} failed assertion(s).`);
    process.exitCode = 1;
  } else {
    console.log('E2E PASSED: Firebase auth, bootstrapping, storage upload, and full hierarchy CRUD verified.');
  }
}

main().catch(console.error);
