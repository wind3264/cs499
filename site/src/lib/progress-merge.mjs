// Progress document shape, shared by the browser and the server:
//   { "<lessonId>": { "<step>": { "done": boolean, "t": <ms timestamp of last change> } } }
// Merging keeps, for every lesson step, whichever side changed it most recently,
// so unchecking a box is preserved just like checking one.

export const STEPS = ['read', 'tutor', 'problems', 'lab'];
const LESSON_ID = /^\d{2}\.\d{2}$/;
const MAX_LESSONS = 2000;

/** Drop anything that is not a well-formed progress entry. */
export function sanitize(doc) {
	const out = {};
	if (!doc || typeof doc !== 'object' || Array.isArray(doc)) return out;
	let count = 0;
	for (const [id, steps] of Object.entries(doc)) {
		if (!LESSON_ID.test(id) || !steps || typeof steps !== 'object') continue;
		if (++count > MAX_LESSONS) break;
		for (const step of STEPS) {
			const e = steps[step];
			if (e && typeof e.done === 'boolean' && Number.isFinite(e.t)) {
				(out[id] ??= {})[step] = { done: e.done, t: e.t };
			}
		}
	}
	return out;
}

/** Merge two progress documents; the newer entry wins for each lesson step. */
export function merge(a, b) {
	const out = structuredClone(a);
	for (const [id, steps] of Object.entries(b)) {
		for (const [step, e] of Object.entries(steps)) {
			const cur = out[id]?.[step];
			if (!cur || e.t > cur.t) (out[id] ??= {})[step] = e;
		}
	}
	return out;
}
