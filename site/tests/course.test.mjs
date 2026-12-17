import assert from 'node:assert/strict';
import { test } from 'node:test';
import { empty } from '../src/lib/progress-merge.mjs';
import { activity, continueTarget, dayKey, lessonState, shiftDay, streaks } from '../src/scripts/course.ts';

const L = (id, steps = ['read', 'tutor', 'problems', 'lab']) => ({ id, title: `T${id}`, href: `/l/${id}/`, unit: +id.slice(0, 2), hours: 2, steps });
const lessons = [L('00.01', ['read']), L('00.02'), L('00.03'), L('01.01')];
const all = (t) => Object.fromEntries(['read', 'tutor', 'problems', 'lab'].map((s) => [s, { done: true, t }]));

test('lesson states', () => {
	const doc = { ...empty(), lessons: { '00.02': { read: { done: true, t: 1 } }, '00.03': all(1) } };
	assert.deepEqual(lessons.map((l) => lessonState(doc, l)), ['todo', 'started', 'done', 'todo']);
});

test('continue: start, continue at a section, then next after a finished lesson', () => {
	assert.equal(continueTarget(empty(), lessons).kind, 'start');
	assert.equal(continueTarget(empty(), lessons).lesson.id, '00.01');
	const ticked = { ...empty(), lessons: { '00.01': all(1) } };
	assert.deepEqual([continueTarget(ticked, lessons).kind, continueTarget(ticked, lessons).lesson.id], ['continue', '00.02']);
	const doc = { ...empty(), viewed: { '00.01': { t: 1 }, '00.03': { t: 9, h: '2-weight-decay', ht: '2. Weight decay' }, '99.99': { t: 50 } } };
	const c = continueTarget(doc, lessons);
	assert.deepEqual([c.kind, c.lesson.id, c.href, c.section], ['continue', '00.03', '/l/00.03/#2-weight-decay', '2. Weight decay']);
	doc.lessons = { '00.03': all(10), '01.01': all(10) };
	const n = continueTarget(doc, lessons);
	assert.deepEqual([n.kind, n.lesson.id, n.after.id], ['next', '00.01', '00.03']); // wraps around past finished 01.01
	doc.lessons['00.01'] = all(11);
	doc.lessons['00.02'] = all(11);
	assert.equal(continueTarget(doc, lessons), null);
});

test('activity counts studied lessons and checked steps per local day', () => {
	const t = new Date(2026, 11, 17, 15).getTime();
	const doc = {
		...empty(),
		lessons: { '00.02': { read: { done: true, t }, tutor: { done: false, t } }, '00.03': { read: { done: true, t } } },
		days: { '2026-12-17': ['00.02', '01.01'], '2026-12-15': ['77.77'] },
	};
	const a = activity(doc, lessons);
	assert.deepEqual([...a.keys()], ['2026-12-17']);
	assert.deepEqual(a.get('2026-12-17'), { key: '2026-12-17', studied: ['00.02', '00.03', '01.01'], steps: 2, score: 5 });
});

test('day arithmetic and streaks', () => {
	assert.equal(shiftDay('2026-12-31', 1), '2027-01-01');
	assert.equal(shiftDay('2026-03-01', -1), '2026-02-28');
	assert.equal(dayKey(new Date(2026, 0, 5, 23, 59).getTime()), '2026-01-05');
	const s = new Set(['2026-12-01', '2026-12-02', '2026-12-03', '2026-12-10', '2026-12-16', '2026-12-17']);
	assert.deepEqual(streaks(s, '2026-12-17'), { current: 2, longest: 3 });
	assert.deepEqual(streaks(s, '2026-12-18'), { current: 2, longest: 3 }); // today not over yet
	assert.deepEqual(streaks(s, '2026-12-19'), { current: 0, longest: 3 });
	assert.deepEqual(streaks(new Set(), '2026-12-19'), { current: 0, longest: 0 });
});
