// Course-level views of the progress document: lesson states, where to continue, activity, and streaks.
import type { ProgressDoc, Step } from './progress';

export type Lesson = { id: string; title: string; href: string; unit: number; hours: number; steps: Step[] };
export type LessonState = 'done' | 'started' | 'todo';

/** A date in the learner's time zone, as YYYY-MM-DD. */
export function dayKey(t: number = Date.now()): string {
	const d = new Date(t);
	return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

export function isDone(doc: ProgressDoc, id: string, step: Step): boolean {
	return doc.lessons[id]?.[step]?.done ?? false;
}

let lessonsPromise: Promise<Lesson[]> | undefined;

/** Every published lesson in course order (fetched once per page). */
export function loadLessons(): Promise<Lesson[]> {
	lessonsPromise ??= fetch('/lessons.json').then((r) => r.json());
	return lessonsPromise;
}

export function stepsDone(doc: ProgressDoc, l: Lesson): number {
	return l.steps.filter((s) => isDone(doc, l.id, s)).length;
}

export function lessonState(doc: ProgressDoc, l: Lesson): LessonState {
	const n = stepsDone(doc, l);
	return n === l.steps.length ? 'done' : n > 0 ? 'started' : 'todo';
}

export type Continue = {
	kind: 'continue' | 'next' | 'start';
	lesson: Lesson;
	href: string;
	/** For "continue": the section the reader was last in, if known. */
	section?: string;
	/** For "next": the lesson that was last viewed and is now complete. */
	after?: Lesson;
};

/**
 * Where to pick up: the last lesson viewed, at the section the reader was in.
 * If that lesson is complete, the next unfinished lesson after it; with no visits, the first unfinished lesson
 * ("start" if nothing has been checked off yet).
 */
export function continueTarget(doc: ProgressDoc, lessons: Lesson[]): Continue | null {
	const byId = new Map(lessons.map((l) => [l.id, l]));
	const last = Object.entries(doc.viewed)
		.filter(([id]) => byId.has(id))
		.sort((a, b) => b[1].t - a[1].t)[0];
	if (!last) {
		// No visits recorded (for example, progress from before visits were tracked): the first unfinished lesson.
		const first = lessons.find((l) => lessonState(doc, l) !== 'done');
		const anyProgress = lessons.some((l) => lessonState(doc, l) !== 'todo');
		return first ? { kind: anyProgress ? 'continue' : 'start', lesson: first, href: first.href } : null;
	}
	const [id, view] = last;
	const lesson = byId.get(id)!;
	if (lessonState(doc, lesson) !== 'done') {
		return {
			kind: 'continue',
			lesson,
			href: view.h ? `${lesson.href}#${view.h}` : lesson.href,
			section: view.ht,
		};
	}
	const i = lessons.indexOf(lesson);
	const next = [...lessons.slice(i + 1), ...lessons.slice(0, i)].find((l) => lessonState(doc, l) !== 'done');
	return next ? { kind: 'next', lesson: next, href: next.href, after: lesson } : null;
}

export type Day = { key: string; studied: string[]; steps: number; score: number };

/** Activity per local day: lessons studied (from visits) plus lesson steps checked off that day. */
export function activity(doc: ProgressDoc, lessons: Lesson[]): Map<string, Day> {
	const known = new Set(lessons.map((l) => l.id));
	const days = new Map<string, Day>();
	const get = (key: string) => {
		let d = days.get(key);
		if (!d) days.set(key, (d = { key, studied: [], steps: 0, score: 0 }));
		return d;
	};
	for (const [key, ids] of Object.entries(doc.days)) {
		get(key).studied = ids.filter((id) => known.has(id));
	}
	for (const [id, steps] of Object.entries(doc.lessons)) {
		if (!known.has(id)) continue;
		for (const e of Object.values(steps)) {
			if (!e?.done) continue;
			const d = get(dayKey(e.t));
			d.steps++;
			if (!d.studied.includes(id)) d.studied.push(id);
		}
	}
	for (const d of days.values()) {
		d.studied.sort();
		d.score = d.studied.length + d.steps;
	}
	for (const [key, d] of days) if (d.score === 0) days.delete(key);
	return days;
}

/** Shift a YYYY-MM-DD key by whole days (calendar arithmetic, so daylight-saving changes do not matter). */
export function shiftDay(key: string, by: number): string {
	const [y, m, d] = key.split('-').map(Number);
	return dayKey(new Date(y, m - 1, d + by).getTime());
}

/** The longest run of consecutive active days, and the run ending today (or yesterday, since today is not over). */
export function streaks(active: Set<string>, today: string = dayKey()): { current: number; longest: number } {
	let longest = 0;
	for (const key of active) {
		if (active.has(shiftDay(key, -1))) continue; // only count from the start of each run
		let n = 0;
		for (let k = key; active.has(k); k = shiftDay(k, 1)) n++;
		longest = Math.max(longest, n);
	}
	let current = 0;
	for (let k = active.has(today) ? today : shiftDay(today, -1); active.has(k); k = shiftDay(k, -1)) current++;
	return { current, longest };
}
