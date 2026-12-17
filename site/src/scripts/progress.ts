// Client-side progress store.
// Progress always lives in localStorage so the site works signed out.
// When the learner is signed in, every change is also merged into their account,
// so clearing browser data or switching devices loses nothing.
import { merge, sanitize, STEPS } from '../lib/progress-merge.mjs';

export type Step = (typeof STEPS)[number];
type Entry = { done: boolean; t: number };
export type ProgressDoc = Record<string, Partial<Record<Step, Entry>>>;
export type User = { name: string; email: string; image?: string | null };

const KEY = 'cs499-progress-v1';
const EVENT = 'cs499:progress';

export function loadLocal(): ProgressDoc {
	try {
		return sanitize(JSON.parse(localStorage.getItem(KEY) ?? '{}'));
	} catch {
		return {};
	}
}

function saveLocal(doc: ProgressDoc) {
	localStorage.setItem(KEY, JSON.stringify(doc));
	window.dispatchEvent(new CustomEvent(EVENT));
}

export function isDone(doc: ProgressDoc, id: string, step: Step): boolean {
	return doc[id]?.[step]?.done ?? false;
}

export function onChange(fn: () => void) {
	window.addEventListener(EVENT, fn);
	// Changes made in another tab.
	window.addEventListener('storage', (e) => e.key === KEY && fn());
}

let userPromise: Promise<User | null> | undefined;

/** The signed-in user, or null. Fails closed (null) if the auth API is unreachable. */
export function currentUser(): Promise<User | null> {
	userPromise ??= fetch('/api/auth/get-session', { credentials: 'same-origin' })
		.then((r) => (r.ok ? r.json() : null))
		.then((s) => s?.user ?? null)
		.catch(() => null);
	return userPromise;
}

async function pushToServer(doc: ProgressDoc) {
	const res = await fetch('/api/progress', {
		method: 'PUT',
		credentials: 'same-origin',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify(doc),
	});
	if (!res.ok) throw new Error(`progress sync failed: ${res.status}`);
	// The server returns the merge of both sides; adopt it (plus anything changed meanwhile).
	saveLocal(merge(loadLocal(), sanitize(await res.json())));
}

let pushTimer: number | undefined;
function schedulePush() {
	window.clearTimeout(pushTimer);
	pushTimer = window.setTimeout(async () => {
		if (await currentUser()) pushToServer(loadLocal()).catch(console.warn);
	}, 400);
}

export function setStep(id: string, step: Step, done: boolean) {
	const doc = loadLocal();
	(doc[id] ??= {})[step] = { done, t: Date.now() };
	saveLocal(doc);
	schedulePush();
}

/** Merge local and server progress once per page load (no-op when signed out). */
export async function syncOnLoad() {
	navigator.storage?.persist?.().catch(() => {});
	if (await currentUser()) await pushToServer(loadLocal()).catch(console.warn);
}

export function exportFile() {
	const blob = new Blob([JSON.stringify(loadLocal(), null, 2)], { type: 'application/json' });
	const a = document.createElement('a');
	a.href = URL.createObjectURL(blob);
	a.download = `cs499-progress-${new Date().toISOString().slice(0, 10)}.json`;
	a.click();
	URL.revokeObjectURL(a.href);
}

export async function importFile(file: File) {
	const incoming = sanitize(JSON.parse(await file.text()));
	saveLocal(merge(loadLocal(), incoming));
	schedulePush();
}

export async function signIn() {
	const res = await fetch('/api/auth/sign-in/social', {
		method: 'POST',
		credentials: 'same-origin',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify({ provider: 'github', callbackURL: location.href }),
	});
	const data = await res.json().catch(() => null);
	if (!res.ok || !data?.url) throw new Error('Sign-in is unavailable right now.');
	location.href = data.url;
}

export async function signOut() {
	await fetch('/api/auth/sign-out', {
		method: 'POST',
		credentials: 'same-origin',
		headers: { 'content-type': 'application/json' },
		body: '{}',
	});
	location.reload();
}
