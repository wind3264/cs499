// Progress document shape (version 2), shared by the browser and the server:
//   {
//     "v": 2,
//     "lessons": { "<lessonId>": { "<step>": { "done": boolean, "t": <ms timestamp of last change> } } },
//     "viewed":  { "<lessonId>": { "t": <ms of last visit>, "h"?: "<heading id>", "ht"?: "<heading text>" } },
//     "days":    { "<YYYY-MM-DD>": ["<lessonId>", ...] }   // lessons studied on that (local) day
//   }
// Version 1 documents were just the "lessons" map; sanitize() upgrades them.
// Every part merges without coordination, so devices can sync in any order:
// lesson steps and views keep the most recent entry, and days take the union of lessons.

export const STEPS = ['read', 'tutor', 'problems', 'lab'];
const LESSON_ID = /^\d{2}\.\d{2}$/;
const DAY = /^\d{4}-\d{2}-\d{2}$/;
const HEADING_ID = /^[a-z0-9][a-z0-9-]{0,99}$/;
const MAX_LESSONS = 2000;
const MAX_DAYS = 1500;
const MAX_PER_DAY = 100;

export function empty() {
	return { v: 2, lessons: {}, viewed: {}, days: {} };
}

const isObject = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);

function sanitizeLessons(src) {
	const out = {};
	if (!isObject(src)) return out;
	let count = 0;
	for (const [id, steps] of Object.entries(src)) {
		if (!LESSON_ID.test(id) || !isObject(steps)) continue;
		if (++count > MAX_LESSONS) break;
		for (const step of STEPS) {
			const e = steps[step];
			if (isObject(e) && typeof e.done === 'boolean' && Number.isFinite(e.t)) {
				(out[id] ??= {})[step] = { done: e.done, t: e.t };
			}
		}
	}
	return out;
}

function sanitizeViewed(src) {
	const out = {};
	if (!isObject(src)) return out;
	let count = 0;
	for (const [id, e] of Object.entries(src)) {
		if (!LESSON_ID.test(id) || !isObject(e) || !Number.isFinite(e.t)) continue;
		if (++count > MAX_LESSONS) break;
		const entry = { t: e.t };
		if (typeof e.h === 'string' && HEADING_ID.test(e.h)) {
			entry.h = e.h;
			if (typeof e.ht === 'string') entry.ht = e.ht.slice(0, 120);
		}
		out[id] = entry;
	}
	return out;
}

function sanitizeDays(src) {
	const out = {};
	if (!isObject(src)) return out;
	const keys = Object.keys(src).filter((d) => DAY.test(d)).sort().slice(-MAX_DAYS);
	for (const d of keys) {
		if (!Array.isArray(src[d])) continue;
		const ids = [...new Set(src[d].filter((id) => typeof id === 'string' && LESSON_ID.test(id)))].sort();
		if (ids.length) out[d] = ids.slice(0, MAX_PER_DAY);
	}
	return out;
}

/** Drop anything malformed, and upgrade a version 1 document. */
export function sanitize(doc) {
	if (!isObject(doc)) return empty();
	if (doc.v !== 2) return { ...empty(), lessons: sanitizeLessons(doc) };
	return {
		v: 2,
		lessons: sanitizeLessons(doc.lessons),
		viewed: sanitizeViewed(doc.viewed),
		days: sanitizeDays(doc.days),
	};
}

/** Merge two sanitized documents. Commutative, associative, and idempotent. */
export function merge(a, b) {
	const out = structuredClone(a);
	for (const [id, steps] of Object.entries(b.lessons)) {
		for (const [step, e] of Object.entries(steps)) {
			const cur = out.lessons[id]?.[step];
			if (!cur || newer(e, cur)) (out.lessons[id] ??= {})[step] = e;
		}
	}
	for (const [id, e] of Object.entries(b.viewed)) {
		const cur = out.viewed[id];
		if (!cur || newer(e, cur)) out.viewed[id] = e;
	}
	for (const [d, ids] of Object.entries(b.days)) {
		out.days[d] = [...new Set([...(out.days[d] ?? []), ...ids])].sort().slice(0, MAX_PER_DAY);
	}
	return sanitize(out);
}

// Later timestamp wins; exact ties are broken by content so that merge order never matters.
function newer(x, y) {
	if (x.t !== y.t) return x.t > y.t;
	return JSON.stringify(x) > JSON.stringify(y);
}
