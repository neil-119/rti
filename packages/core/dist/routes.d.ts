import type { Context, Hono } from 'hono';
import { type AuthContext } from '@rti/protocol';
import type { CoreRtiStore } from './store.js';
export interface CoreRouteDeps<TEnv extends Record<string, any> = Record<string, any>> {
    authenticate: (c: Context<TEnv>) => Promise<AuthContext | Response>;
    getStore: (c: Context<TEnv>) => CoreRtiStore;
    requireRunnerExistsOnAck?: boolean;
    defaultRunnerName?: string;
}
export declare function registerCoreControlPlaneRoutes<TEnv extends Record<string, any> = Record<string, any>>(app: Hono<TEnv>, deps: CoreRouteDeps<TEnv>): void;
