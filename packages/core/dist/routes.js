import { validateSafetensorsPolicy } from '@rti/protocol';
import { readJsonObject, safeDecodeSegment } from './http.js';
export function registerCoreControlPlaneRoutes(app, deps) {
    const defaultRunnerName = deps.defaultRunnerName ?? 'gpu-runner';
    app.get('/runners', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const store = deps.getStore(c);
        return c.json(await store.listRunners(auth.tenantId));
    });
    app.post('/runners/register', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const store = deps.getStore(c);
        try {
            const bodyRes = await readJsonObject(c.req.raw);
            if (!bodyRes.ok)
                return c.json({ error: bodyRes.error }, bodyRes.status);
            const body = bodyRes.data;
            const inventory = Array.isArray(body.inventory)
                ? body.inventory
                : [];
            validateSafetensorsPolicy({ inventory });
            const runner = await store.registerRunner({
                id: typeof body.id === 'string' && body.id.trim() ? body.id.trim() : undefined,
                tenant_id: auth.tenantId,
                uid: auth.uid,
                name: String(body.name || defaultRunnerName).trim() || defaultRunnerName,
                capabilities: body.capabilities && typeof body.capabilities === 'object'
                    ? body.capabilities
                    : {},
                inventory,
                auto_unload_models: Boolean(body.auto_unload_models)
            });
            return c.json({ runner }, 201);
        }
        catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            const status = msg.includes('another tenant') ? 403 : 400;
            return c.json({ error: msg }, status);
        }
    });
    app.post('/runners/heartbeat', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const store = deps.getStore(c);
        try {
            const bodyRes = await readJsonObject(c.req.raw);
            if (!bodyRes.ok)
                return c.json({ error: bodyRes.error }, bodyRes.status);
            const body = bodyRes.data;
            const inventory = Array.isArray(body.inventory)
                ? body.inventory
                : undefined;
            if (inventory)
                validateSafetensorsPolicy({ inventory });
            const updated = await store.heartbeatRunner(String(body.runner_id || body.id || ''), auth.tenantId, inventory, body.capabilities && typeof body.capabilities === 'object'
                ? body.capabilities
                : undefined);
            return c.json({ ok: Boolean(updated), runner: updated }, updated ? 200 : 404);
        }
        catch (err) {
            return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
        }
    });
    app.get('/runners/:id', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const runnerId = safeDecodeSegment(c.req.param('id'));
        if (!runnerId)
            return c.json({ error: 'Invalid runner ID encoding' }, 400);
        const runner = await deps.getStore(c).getRunner(runnerId, auth.tenantId);
        return runner ? c.json(runner) : c.json({ error: 'Runner not found' }, 404);
    });
    app.patch('/runners/:id', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const runnerId = safeDecodeSegment(c.req.param('id'));
        if (!runnerId)
            return c.json({ error: 'Invalid runner ID encoding' }, 400);
        try {
            const bodyRes = await readJsonObject(c.req.raw);
            if (!bodyRes.ok)
                return c.json({ error: bodyRes.error }, bodyRes.status);
            const body = bodyRes.data;
            const inventory = Array.isArray(body.inventory)
                ? body.inventory
                : undefined;
            if (inventory)
                validateSafetensorsPolicy({ inventory });
            const updated = await deps.getStore(c).updateRunner(runnerId, auth.tenantId, {
                name: typeof body.name === 'string' ? body.name : undefined,
                status: typeof body.status === 'string' ? body.status : undefined,
                capabilities: body.capabilities && typeof body.capabilities === 'object'
                    ? body.capabilities
                    : undefined,
                inventory,
                auto_unload_models: typeof body.auto_unload_models === 'boolean' ? body.auto_unload_models : undefined
            });
            return updated ? c.json(updated) : c.json({ error: 'Runner not found' }, 404);
        }
        catch (err) {
            return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
        }
    });
    app.delete('/runners/:id', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const store = deps.getStore(c);
        if (!store.deleteRunner)
            return c.json({ error: 'Not found' }, 404);
        const runnerId = safeDecodeSegment(c.req.param('id'));
        if (!runnerId)
            return c.json({ error: 'Invalid runner ID encoding' }, 400);
        const deleted = await store.deleteRunner(runnerId, auth.tenantId);
        return deleted ? c.body(null, 204) : c.json({ error: 'Runner not found' }, 404);
    });
    app.post('/runners/:id/heartbeat', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const runnerId = safeDecodeSegment(c.req.param('id'));
        if (!runnerId)
            return c.json({ error: 'Invalid runner ID encoding' }, 400);
        try {
            const bodyRes = await readJsonObject(c.req.raw, 256 * 1024, { allowEmpty: true });
            if (!bodyRes.ok)
                return c.json({ error: bodyRes.error }, bodyRes.status);
            const body = bodyRes.data;
            const inventory = Array.isArray(body.inventory)
                ? body.inventory
                : undefined;
            if (inventory)
                validateSafetensorsPolicy({ inventory });
            const status = typeof body.status === 'string' ? body.status : 'online';
            const updated = await deps.getStore(c).heartbeatRunner(runnerId, auth.tenantId, inventory, body.capabilities && typeof body.capabilities === 'object'
                ? body.capabilities
                : undefined, status);
            return updated ? c.json(updated) : c.json({ error: 'Runner not found' }, 404);
        }
        catch (err) {
            return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
        }
    });
    app.post('/runners/:id/ack', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const runnerId = safeDecodeSegment(c.req.param('id'));
        if (!runnerId)
            return c.json({ error: 'Invalid runner ID encoding' }, 400);
        const store = deps.getStore(c);
        if (deps.requireRunnerExistsOnAck) {
            const runner = await store.getRunner(runnerId, auth.tenantId);
            if (!runner)
                return c.json({ error: 'Runner not found' }, 404);
        }
        const bodyRes = await readJsonObject(c.req.raw, 256 * 1024, { allowEmpty: true });
        if (!bodyRes.ok)
            return c.json({ error: bodyRes.error }, bodyRes.status);
        const body = bodyRes.data;
        const jobIds = Array.isArray(body.job_ids) ? body.job_ids.map(String) : [];
        const messageIds = Array.isArray(body.message_ids) ? body.message_ids.map(String) : [];
        const result = await store.ackRunnerInbox(auth.tenantId, runnerId, jobIds, messageIds);
        return c.json(result);
    });
    app.post('/runners/:id/messages', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const runnerId = safeDecodeSegment(c.req.param('id'));
        if (!runnerId)
            return c.json({ error: 'Invalid runner ID encoding' }, 400);
        try {
            const bodyRes = await readJsonObject(c.req.raw);
            if (!bodyRes.ok)
                return c.json({ error: bodyRes.error }, bodyRes.status);
            const body = bodyRes.data;
            const receipt = await deps.getStore(c).recordRunnerMessage({
                tenant_id: auth.tenantId,
                runner_id: runnerId,
                client_message_id: String(body.client_message_id || globalThis.crypto.randomUUID()),
                kind: String(body.kind || 'status'),
                payload: body.payload && typeof body.payload === 'object'
                    ? body.payload
                    : {}
            });
            return c.json(receipt, 201);
        }
        catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            return c.json({ error: msg }, msg.includes('not found') ? 404 : 400);
        }
    });
    app.get('/runners/:id/receipts', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const runnerId = safeDecodeSegment(c.req.param('id'));
        if (!runnerId)
            return c.json({ error: 'Invalid runner ID encoding' }, 400);
        const store = deps.getStore(c);
        if (deps.requireRunnerExistsOnAck) {
            const runner = await store.getRunner(runnerId, auth.tenantId);
            if (!runner)
                return c.json({ error: 'Runner not found' }, 404);
        }
        return c.json(await store.listRunnerReceipts(auth.tenantId, runnerId));
    });
    app.get('/takes', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const status = c.req.query('status') || undefined;
        return c.json(await deps.getStore(c).listTakes(auth.tenantId, { status }));
    });
    app.get('/takes/:id', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const takeId = safeDecodeSegment(c.req.param('id'));
        if (!takeId)
            return c.json({ error: 'Invalid take ID encoding' }, 400);
        const take = await deps.getStore(c).getTake(takeId, auth.tenantId);
        return take ? c.json(take) : c.json({ error: 'Take not found' }, 404);
    });
    app.get('/profiles', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const profiles = await deps.getStore(c).listProfiles(auth.tenantId);
        return c.json({ profiles, count: profiles.length });
    });
    app.get('/profiles/:id', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const id = safeDecodeSegment(c.req.param('id'));
        if (!id)
            return c.json({ error: 'Invalid profile ID encoding' }, 400);
        const profile = await deps.getStore(c).getProfile(id, auth.tenantId);
        if (!profile) {
            return c.json({ error: `Continuity Profile '${id}' not found` }, 404);
        }
        return c.json({ profile });
    });
    app.delete('/profiles/:id', async (c) => {
        const auth = await deps.authenticate(c);
        if (auth instanceof Response)
            return auth;
        const store = deps.getStore(c);
        if (!store.deleteProfile)
            return c.json({ error: 'Not found' }, 404);
        const id = safeDecodeSegment(c.req.param('id'));
        if (!id)
            return c.json({ error: 'Invalid profile ID encoding' }, 400);
        const deleted = await store.deleteProfile(id, auth.tenantId);
        if (!deleted) {
            return c.json({ error: `Continuity Profile '${id}' not found` }, 404);
        }
        return c.body(null, 204);
    });
}
