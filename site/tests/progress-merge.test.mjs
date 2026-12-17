import assert from 'node:assert/strict';
import { test } from 'node:test';
import { empty, merge, sanitize } from '../src/lib/progress-merge.mjs';

const doc = (parts) => sanitize({ ...empty(), ...parts });

test('upgrades a version 1 document', () => {
	const v1 = { '04.03': { read: { done: true, t: 5 }, bogus: { done: true, t: 1 } }, junk: 3 };
	assert.deepEqual(sanitize(v1), { ...empty(), lessons: { '04.03': { read: { done: true, t: 5 } } } });
	assert.deepEqual(sanitize(null), empty());
	assert.deepEqual(sanitize([]), empty());
});

test('drops malformed entries', () => {
	const d = sanitize({
		v: 2,
		lessons: { '1.1': { read: { done: true, t: 1 } } },
		viewed: { '04.01': { t: 'x' }, '04.02': { t: 3, h: 'Bad Id!', ht: 'x' }, '04.03': { t: 4, h: '2-weight-decay', ht: 'a'.repeat(500) } },
		days: { '2026-12-17': ['04.03', '04.03', 'nope', 7], yesterday: ['04.01'], '2026-12-16': [] },
	});
	assert.deepEqual(d.lessons, {});
	assert.deepEqual(d.viewed['04.02'], { t: 3 });
	assert.equal(d.viewed['04.03'].ht.length, 120);
	assert.equal(d.viewed['04.01'], undefined);
	assert.deepEqual(d.days, { '2026-12-17': ['04.03'] });
});

test('newest entry wins for steps and views; days are unioned', () => {
	const a = doc({
		lessons: { '04.01': { read: { done: true, t: 10 } } },
		viewed: { '04.01': { t: 10, h: 'summary', ht: 'Summary' } },
		days: { '2026-12-16': ['04.01'] },
	});
	const b = doc({
		lessons: { '04.01': { read: { done: false, t: 20 }, lab: { done: true, t: 5 } } },
		viewed: { '04.01': { t: 5 }, '04.02': { t: 7 } },
		days: { '2026-12-16': ['04.02'], '2026-12-17': ['04.02'] },
	});
	const m = merge(a, b);
	assert.deepEqual(m.lessons['04.01'], { read: { done: false, t: 20 }, lab: { done: true, t: 5 } });
	assert.deepEqual(m.viewed, { '04.01': { t: 10, h: 'summary', ht: 'Summary' }, '04.02': { t: 7 } });
	assert.deepEqual(m.days, { '2026-12-16': ['04.01', '04.02'], '2026-12-17': ['04.02'] });
});

test('merge is commutative, associative, and idempotent', () => {
	const a = doc({ lessons: { '01.01': { read: { done: true, t: 3 } } }, viewed: { '01.01': { t: 3, h: 'a' } }, days: { '2026-01-01': ['01.01'] } });
	const b = doc({ lessons: { '01.01': { read: { done: false, t: 3 } } }, viewed: { '01.01': { t: 3, h: 'b' } }, days: { '2026-01-01': ['01.02'] } });
	const c = doc({ lessons: { '01.02': { tutor: { done: true, t: 9 } } }, viewed: { '01.02': { t: 1 } }, days: { '2026-01-02': ['01.02'] } });
	assert.deepEqual(merge(a, b), merge(b, a)); // equal timestamps still give one answer
	assert.deepEqual(merge(merge(a, b), c), merge(a, merge(b, c)));
	assert.deepEqual(merge(a, a), a);
});

test('a version 1 client document merges into a version 2 one', () => {
	const server = doc({ viewed: { '04.05': { t: 50 } } });
	const oldClient = sanitize({ '04.05': { read: { done: true, t: 60 } } });
	const m = merge(server, oldClient);
	assert.deepEqual(m.viewed, { '04.05': { t: 50 } });
	assert.deepEqual(m.lessons, { '04.05': { read: { done: true, t: 60 } } });
});
