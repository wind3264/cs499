// Better Auth options shared by the running site (src/lib/auth.ts) and the
// migration script (scripts/migrate.mjs), so both always agree on the schema.
import { Pool } from 'pg';

/** @param {{ DATABASE_URL: string, GITHUB_CLIENT_ID: string, GITHUB_CLIENT_SECRET: string, BETTER_AUTH_SECRET: string, BETTER_AUTH_URL: string }} env */
export function authOptions(env) {
	return {
		database: new Pool({ connectionString: strictSsl(env.DATABASE_URL), max: 3 }),
		secret: env.BETTER_AUTH_SECRET,
		baseURL: env.BETTER_AUTH_URL,
		socialProviders: {
			github: {
				clientId: env.GITHUB_CLIENT_ID,
				clientSecret: env.GITHUB_CLIENT_SECRET,
			},
		},
	};
}

// Neon hands out `sslmode=require`; pin today's meaning of it (full certificate
// verification) explicitly so a future pg upgrade cannot silently weaken it.
function strictSsl(connectionString) {
	const url = new URL(connectionString);
	if (url.searchParams.has('sslmode')) url.searchParams.set('sslmode', 'verify-full');
	return url.toString();
}

// The progress table is ours, not Better Auth's. One row per user holding the
// merged progress document (see src/lib/progress-merge.mjs).
export const PROGRESS_TABLE_SQL = `
CREATE TABLE IF NOT EXISTS progress (
	user_id TEXT PRIMARY KEY REFERENCES "user"(id) ON DELETE CASCADE,
	data JSONB NOT NULL DEFAULT '{}'::jsonb,
	updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)`;
