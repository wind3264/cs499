// Client-side progress store.
// Progress always lives in localStorage so the site works signed out.
// When the learner is signed in, every change is also merged into their account,
// so clearing browser data or switching devices loses nothing.
import { empty, merge, sanitize, STEPS } from '../lib/progress-merge.mjs';
import { dayKey, isDone } from './course';

export { dayKey, isDone };

export type Step = (typeof STEPS)[number];
type Entry = { done: boolean; t: number };
export type View = { t: number; h?: string; ht?: string };
export type ProgressDoc = {
	v: 2;
	lessons: Record<string, Partial<Record<Step, Entry>>>;
	viewed: Record<string, View>;
	days: Record<string, string[]>;
};
export type User = { name: string; email: string; image?: string | null };

const KEY = 'cs499-progress-v2';
const OLD_KEY = 'cs499-progress-v1';
const EVENT = 'cs499:progress';

export function loadLocal(): ProgressDoc {
	try {
		return sanitize(JSON.parse(localStorage.getItem(KEY) ?? localStorage.getItem(OLD_KEY) ?? '{}'));
	} catch {
		return empty();
	}
}

function saveLocal(doc: ProgressDoc) {
	localStorage.setItem(KEY, JSON.stringify(doc));
	window.dispatchEvent(new CustomEvent(EVENT));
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

async function pushToServer(doc: ProgressDoc, keepalive = false) {
	const res = await fetch('/api/progress', {
		method: 'PUT',
		credentials: 'same-origin',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify(doc),
		keepalive,
	});
	if (!res.ok) throw new Error(`progress sync failed: ${res.status}`);
	// The server returns the merge of both sides; adopt it (plus anything changed meanwhile).
	saveLocal(merge(loadLocal(), sanitize(await res.json())));
}

// Checkbox changes are pushed quickly; views and study time, which change often, are batched.
let pushTimer: number | undefined;
let pushDue = Infinity;
function schedulePush(delay: number) {
	const due = Date.now() + delay;
	if (due >= pushDue) return;
	pushDue = due;
	window.clearTimeout(pushTimer);
	pushTimer = window.setTimeout(async () => {
		pushDue = Infinity;
		if (await currentUser()) pushToServer(loadLocal()).catch(console.warn);
	}, delay);
}

// Send anything still pending when the page is left.
window.addEventListener('pagehide', () => {
	if (pushDue === Infinity) return;
	window.clearTimeout(pushTimer);
	pushDue = Infinity;
	currentUser().then((u) => u && pushToServer(loadLocal(), true).catch(() => {}));
});

function update(change: (doc: ProgressDoc) => void, delay: number) {
	const doc = loadLocal();
	change(doc);
	saveLocal(sanitize(doc));
	schedulePush(delay);
}

export function setStep(id: string, step: Step, done: boolean) {
	update((doc) => {
		(doc.lessons[id] ??= {})[step] = { done, t: Date.now() };
	}, 400);
}

/** Remember that this lesson was the last one open, and where in it the reader was. */
export function recordView(id: string, heading?: { id: string; text: string }) {
	update((doc) => {
		doc.viewed[id] = heading ? { t: Date.now(), h: heading.id, ht: heading.text } : { t: Date.now() };
	}, 5000);
}

/** Count this lesson as studied today. */
export function recordStudy(id: string) {
	update((doc) => {
		const day = dayKey();
		doc.days[day] = [...new Set([...(doc.days[day] ?? []), id])];
	}, 5000);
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
	a.download = `cs499-progress-${dayKey()}.json`;
	a.click();
	URL.revokeObjectURL(a.href);
}

export async function importFile(file: File) {
	const incoming = sanitize(JSON.parse(await file.text()));
	saveLocal(merge(loadLocal(), incoming));
	schedulePush(400);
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
