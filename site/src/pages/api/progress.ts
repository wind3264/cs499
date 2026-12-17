import type { APIRoute } from 'astro';
import { auth, db } from '../../lib/auth';
import { merge, sanitize } from '../../lib/progress-merge.mjs';

export const prerender = false;

const MAX_BODY_BYTES = 200_000;

async function userId(request: Request): Promise<string | null> {
	const session = await auth.api.getSession({ headers: request.headers });
	return session?.user.id ?? null;
}

async function load(id: string) {
	const { rows } = await db.query('SELECT data FROM progress WHERE user_id = $1', [id]);
	return sanitize(rows[0]?.data ?? {});
}

const json = (body: unknown, status = 200) =>
	new Response(JSON.stringify(body), {
		status,
		headers: { 'content-type': 'application/json', 'cache-control': 'no-store' },
	});

export const GET: APIRoute = async ({ request }) => {
	const id = await userId(request);
	if (!id) return json({ error: 'not signed in' }, 401);
	return json(await load(id));
};

// Merge the client's document into the stored one and return the result.
export const PUT: APIRoute = async ({ request }) => {
	const id = await userId(request);
	if (!id) return json({ error: 'not signed in' }, 401);
	const text = await request.text();
	if (text.length > MAX_BODY_BYTES) return json({ error: 'too large' }, 413);
	let incoming;
	try {
		incoming = sanitize(JSON.parse(text));
	} catch {
		return json({ error: 'invalid JSON' }, 400);
	}
	const client = await db.connect();
	try {
		await client.query('BEGIN');
		// Lock the row (creating it if needed) so concurrent tabs cannot lose updates.
		await client.query(
			'INSERT INTO progress (user_id) VALUES ($1) ON CONFLICT (user_id) DO NOTHING',
			[id],
		);
		const { rows } = await client.query('SELECT data FROM progress WHERE user_id = $1 FOR UPDATE', [id]);
		const merged = merge(sanitize(rows[0].data), incoming);
		await client.query('UPDATE progress SET data = $2, updated_at = now() WHERE user_id = $1', [
			id,
			JSON.stringify(merged),
		]);
		await client.query('COMMIT');
		return json(merged);
	} catch (err) {
		await client.query('ROLLBACK');
		throw err;
	} finally {
		client.release();
	}
};
