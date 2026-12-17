import { getCollection } from 'astro:content';
import { units } from '../data/units.mjs';

export type LessonInfo = {
	id: string;
	title: string;
	href: string;
	unit: number;
	hours: number;
	steps: string[];
};

let cache: Promise<LessonInfo[]> | undefined;

/** Every lesson on the site, in course order. */
export function getLessons(): Promise<LessonInfo[]> {
	cache ??= getCollection('docs', (e) => e.data.lesson !== undefined).then((entries) =>
		entries
			.map((e) => ({
				id: e.data.lesson!.id,
				title: e.data.title,
				href: `/${e.id}/`,
				unit: Number(e.data.lesson!.id.slice(0, 2)),
				hours: e.data.lesson!.hours,
				steps: e.data.lesson!.steps,
			}))
			.sort((a, b) => a.id.localeCompare(b.id)),
	);
	return cache;
}

export function unitTitle(n: number): string {
	return units.find((u) => u.n === n)?.title ?? `Unit ${n}`;
}
