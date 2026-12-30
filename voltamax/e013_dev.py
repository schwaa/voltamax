"""Independently authored multilingual development fixtures for E013."""
from textwrap import dedent

from .e013_judge import run_tests


def _source(text):
    return dedent(text).strip('\n') + '\n'


def _case(slug, language, issue, files, fix, public, hidden, *, typing=None):
    task = {
        'id': f'e013-dev-{slug}',
        'language': language,
        'issue': dedent(issue).strip(),
        'files': {f'repo/{name}': _source(text) for name, text in files.items()},
        'fix': {f'repo/{name}': _source(text) for name, text in fix.items()},
        'public': _source(public),
        'hidden': _source(hidden),
    }
    if typing is not None:
        task['typing'] = _source(typing)
    return task


def verify_fixture(task):
    for suite in ('public', 'hidden'):
        if run_tests(task, task['files'], suite)['passed']:
            raise ValueError(f"{task['id']}: starter passes {suite}")
        if not (result := run_tests(task, task['files'] | task['fix'], suite))['passed']:
            raise ValueError(f"{task['id']}: reference fails {suite}: {result}")


TASKS = [
    _case(
        'notice-inbox', 'javascript',
        """
        Repair the notice inbox; keep the CommonJS exports in both files.

        In revisions.js, currentNotices(events) receives an array of objects with
        id (nonempty string), revision (nonnegative integer), and text (string
        or null). For each id use its highest revision, with the LAST input
        record winning equal revisions. A winning null text is a deletion;
        any string, even empty, is live. Return the winning live records as
        {id, revision, text} objects in ascending id order using ordinary JS
        string comparison, not locale collation. Ids are arbitrary strings.

        In inbox.js, inbox(events, after, limit) pages the live records in
        that same order. after is null for the first page, otherwise skip ids
        less than or equal to it, whether or not it is a live id. limit is a
        positive integer. Return {items, next}, where items is the page and
        next is its last id only if there are further live records, otherwise
        null (including an empty page). Neither function may mutate inputs.
        """,
        {
            'revisions.js': """
                function currentNotices(events) {
                    const rows = new Map();
                    for (const event of events) {
                        if (event.text) rows.set(event.id, event);
                        else rows.delete(event.id);
                    }
                    return [...rows.values()];
                }

                module.exports = {currentNotices};
            """,
            'inbox.js': """
                const {currentNotices} = require('./revisions');

                function inbox(events, after, limit) {
                    const rows = currentNotices(events);
                    const start = after === null ? 0 : rows.findIndex(row => row.id === after) + 1;
                    const items = rows.slice(start, start + limit);
                    return {items, next: items.length ? items[items.length - 1].id : null};
                }

                module.exports = {inbox};
            """,
        },
        {
            'revisions.js': """
                function currentNotices(events) {
                    const rows = new Map();
                    for (const event of events) {
                        const present = rows.get(event.id);
                        if (!present || present.revision <= event.revision) rows.set(event.id, event);
                    }
                    return [...rows.values()].filter(row => row.text !== null)
                        .sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
                        .map(({id, revision, text}) => ({id, revision, text}));
                }

                module.exports = {currentNotices};
            """,
            'inbox.js': """
                const {currentNotices} = require('./revisions');

                function inbox(events, after, limit) {
                    const rows = currentNotices(events);
                    const start = after === null ? 0 : rows.findIndex(row => row.id > after);
                    if (start === -1) return {items: [], next: null};
                    const items = rows.slice(start, start + limit);
                    return {items, next: start + items.length < rows.length ? items[items.length - 1].id : null};
                }

                module.exports = {inbox};
            """,
        },
        """
        def row(id, revision, text):
            return dict(id=id, revision=revision, text=text)

        a, b = row('a', 3, 'new'), row('b', 1, '')
        events = [b, a, row('a', 1, None), row('c', 1, 'old'), row('c', 2, None)]
        exercise('revisions.js', 'currentNotices', [events], [a, b])
        exercise('inbox.js', 'inbox', [events, None, 1], dict(items=[a], next='a'))
        exercise('inbox.js', 'inbox', [events, 'aa', 1], dict(items=[b], next=None))
        """,
        """
        def row(id, revision, text):
            return dict(id=id, revision=revision, text=text)

        a, b, c = row('Z', 4, ''), row('__proto__', 5, 'first'), row('a', 0, 'keep')
        events = [c, row('discard', 8, None), row('Z', 4, 'old'), b,
                  row('discard', 7, 'stale'), a, row('__proto__', 3, 'later but older'),
                  row('removed', 2, 'old'), row('removed', 2, None)]
        exercise('revisions.js', 'currentNotices', [events], [a, b, c])
        exercise('inbox.js', 'inbox', [events, '_', 1], dict(items=[b], next='__proto__'))
        exercise('inbox.js', 'inbox', [events, 'a', 7], dict(items=[], next=None))
        exercise('inbox.js', 'inbox', [[], None, 1], dict(items=[], next=None))
        """,
    ),
    _case(
        'parcel-dispatch', 'typescript',
        """
        Repair parcel routing. Preserve the exported TypeScript types and signatures
        in policy.ts and dispatch.ts, and pass strict TypeScript compilation.

        selectRule(order, rules) returns the original winning rule, or undefined.
        Eligible rules have maxWeight at least the order's weight and zone equal to
        the order's zone or '*'. Exact zones outrank '*'; within the same specificity,
        prefer the smallest qualifying maxWeight. Input order breaks remaining ties.
        An order's zone is never '*'. Weights and maxWeight are positive integers.

        dispatch(orders, rules, capacity) returns one decision per order, in input
        order. With no matching rule, reject with reason 'no-rule'. Otherwise use
        only the chosen rule's lane (never fall back if the lane fills). Its remaining
        capacity starts at the lane's own entry in capacity, or zero when absent;
        capacities are nonnegative integer weight units. If insufficient, reject with
        'capacity' and leave the remainder unchanged. Otherwise debit the order's
        weight and queue it. Lane names are arbitrary strings. Do not mutate inputs.
        """,
        {
            'policy.ts': """
                export type Order = { readonly id: string; readonly zone: string; readonly weight: number };
                export type Rule = { readonly zone: string; readonly maxWeight: number; readonly lane: string };

                export function selectRule(order: Order, rules: readonly Rule[]): Rule | undefined {
                    return rules.find(rule => rule.zone === order.zone || rule.zone === '*');
                }
            """,
            'dispatch.ts': """
                import {selectRule, type Order, type Rule} from './policy';

                export type Decision = { id: string; status: 'queued'; lane: string }
                    | { id: string; status: 'rejected'; reason: 'no-rule' | 'capacity' };

                export function dispatch(orders: readonly Order[], rules: readonly Rule[],
                                         capacity: Readonly<Record<string, number>>): Decision[] {
                    return orders.map(order => {
                        const rule = selectRule(order, rules);
                        if (!rule) return {id: order.id, status: 'rejected', reason: 'no-rule'};
                        if (order.weight > capacity[rule.lane]) {
                            return {id: order.id, status: 'rejected', reason: 'capacity'};
                        }
                        return {id: order.id, status: 'queued', lane: rule.lane};
                    });
                }
            """,
        },
        {
            'policy.ts': """
                export type Order = { readonly id: string; readonly zone: string; readonly weight: number };
                export type Rule = { readonly zone: string; readonly maxWeight: number; readonly lane: string };

                export function selectRule(order: Order, rules: readonly Rule[]): Rule | undefined {
                    let selected: Rule | undefined;
                    for (const rule of rules) {
                        if ((rule.zone !== order.zone && rule.zone !== '*') || rule.maxWeight < order.weight) continue;
                        if (!selected || (selected.zone === '*' && rule.zone !== '*') ||
                            (selected.zone === rule.zone && selected.maxWeight > rule.maxWeight)) {
                            selected = rule;
                        }
                    }
                    return selected;
                }
            """,
            'dispatch.ts': """
                import {selectRule, type Order, type Rule} from './policy';

                export type Decision = { id: string; status: 'queued'; lane: string }
                    | { id: string; status: 'rejected'; reason: 'no-rule' | 'capacity' };

                export function dispatch(orders: readonly Order[], rules: readonly Rule[],
                                         capacity: Readonly<Record<string, number>>): Decision[] {
                    const remainder = new Map(Object.entries(capacity));
                    return orders.map(order => {
                        const rule = selectRule(order, rules);
                        if (!rule) return {id: order.id, status: 'rejected', reason: 'no-rule'};
                        const left = remainder.get(rule.lane) ?? 0;
                        if (order.weight > left) return {id: order.id, status: 'rejected', reason: 'capacity'};
                        remainder.set(rule.lane, left - order.weight);
                        return {id: order.id, status: 'queued', lane: rule.lane};
                    });
                }
            """,
        },
        """
        order = dict(id='one', zone='north', weight=3)
        rules = [dict(zone='*', maxWeight=4, lane='fallback'),
                 dict(zone='north', maxWeight=8, lane='large'),
                 dict(zone='north', maxWeight=3, lane='small')]
        exercise('policy.ts', 'selectRule', [order, rules], rules[2], identity=(1, 2))
        exercise('dispatch.ts', 'dispatch', [[order, dict(order, id='two'), dict(order, id='three', weight=1)],
                 rules, dict(small=4, fallback=100)],
                 [dict(id='one', status='queued', lane='small'), dict(id='two', status='rejected', reason='capacity'),
                  dict(id='three', status='queued', lane='small')])
        """,
        """
        def order(id, zone, weight):
            return dict(id=id, zone=zone, weight=weight)

        def rule(zone, maxWeight, lane):
            return dict(zone=zone, maxWeight=maxWeight, lane=lane)

        rules = [rule('east', 2, 'light'), rule('*', 8, '__proto__'), rule('*', 8, 'late'),
                 rule('west', 5, '__proto__'), rule('west', 5, 'late'), rule('north', 4, 'toString')]
        exercise('policy.ts', 'selectRule', [order('a', 'east', 4), rules], rules[1], identity=(1, 1))
        exercise('policy.ts', 'selectRule', [order('b', 'east', 9), rules], None, undefined=True)
        orders = [order('a', 'east', 4), order('b', 'west', 5), order('c', 'west', 3),
                  order('d', 'north', 3), order('e', 'east', 9), order('f', 'east', 2)]
        exercise('dispatch.ts', 'dispatch', [orders, rules, {'__proto__': 7, 'late': 99, 'light': 2}],
                 [dict(id='a', status='queued', lane='__proto__'), dict(id='b', status='rejected', reason='capacity'),
                  dict(id='c', status='queued', lane='__proto__'), dict(id='d', status='rejected', reason='capacity'),
                  dict(id='e', status='rejected', reason='no-rule'), dict(id='f', status='queued', lane='light')])
        """,
        typing="""
        import { selectRule, type Order, type Rule } from './policy';
        import { dispatch, type Decision } from './dispatch';

        type Assert<T extends true> = T;
        type Equal<A, B> = (<T>() => T extends A ? 1 : 2) extends
                           (<T>() => T extends B ? 1 : 2) ? true : false;
        type ExpectedOrder = { readonly id: string; readonly zone: string; readonly weight: number };
        type ExpectedRule = { readonly zone: string; readonly maxWeight: number; readonly lane: string };
        type ExpectedDecision = { id: string; status: 'queued'; lane: string }
            | { id: string; status: 'rejected'; reason: 'no-rule' | 'capacity' };
        type OrderMatches = Assert<Equal<Order, ExpectedOrder>>;
        type RuleMatches = Assert<Equal<Rule, ExpectedRule>>;
        type DecisionMatches = Assert<Equal<Decision, ExpectedDecision>>;
        type SelectMatches = Assert<Equal<typeof selectRule, (order: Order, rules: readonly Rule[]) => Rule | undefined>>;
        type DispatchMatches = Assert<Equal<typeof dispatch,
            (orders: readonly Order[], rules: readonly Rule[], capacity: Readonly<Record<string, number>>) => Decision[]>>;
        """,
    ),
    _case(
        'badge-ledger', 'sql',
        """
        Repair both SQLite views. Each file must contain one CREATE VIEW statement.
        The existing schema is:

        accounts(account_id TEXT PRIMARY KEY)
        badge_events(event_id INTEGER PRIMARY KEY, account_id TEXT NOT NULL,
                     badge TEXT NOT NULL, recorded_at INTEGER NOT NULL,
                     action TEXT NOT NULL CHECK(action IN ('grant', 'revoke')))

        In active.sql, active_badges(account_id, badge, granted_at) lists one row
        per currently active badge per known account. Use the most recent event for
        each (account_id, badge), ordering by greatest recorded_at and then greatest
        event_id. If it is a grant, granted_at is that event's recorded_at; if it is
        a revoke, omit that badge, including a revoke with no prior grant. Ignore
        events whose accounts do not exist.

        In summary.sql, badge_summary(account_id, active_count, first_badge) lists
        every account exactly once, even if it has no events or active badges. Count
        active badges, not events. first_badge is the active badge with the earliest
        granted_at, breaking ties by smallest badge under SQLite BINARY collation.
        It is NULL when the count is zero. Empty badge names are allowed. Output
        order is unspecified; the views must reflect subsequent table writes.
        """,
        {
            'active.sql': """
                CREATE VIEW active_badges AS
                SELECT account_id, badge, MAX(recorded_at) AS granted_at
                FROM badge_events WHERE action = 'grant'
                GROUP BY account_id, badge;
            """,
            'summary.sql': """
                CREATE VIEW badge_summary AS
                SELECT account_id, COUNT(*) AS active_count, MIN(badge) AS first_badge
                FROM active_badges GROUP BY account_id;
            """,
        },
        {
            'active.sql': """
                CREATE VIEW active_badges AS
                WITH ranked AS (
                    SELECT e.account_id, e.badge, e.recorded_at, e.action,
                           ROW_NUMBER() OVER (PARTITION BY e.account_id, e.badge
                                              ORDER BY e.recorded_at DESC, e.event_id DESC) AS rank
                    FROM badge_events AS e JOIN accounts AS a ON a.account_id = e.account_id
                )
                SELECT account_id, badge, recorded_at AS granted_at
                FROM ranked WHERE rank = 1 AND action = 'grant';
            """,
            'summary.sql': """
                CREATE VIEW badge_summary AS
                WITH rollup AS (
                    SELECT account_id, badge,
                           COUNT(*) OVER (PARTITION BY account_id) AS active_count,
                           ROW_NUMBER() OVER (PARTITION BY account_id
                                              ORDER BY granted_at, badge COLLATE BINARY) AS rank
                    FROM active_badges
                )
                SELECT a.account_id, COALESCE(r.active_count, 0) AS active_count, r.badge AS first_badge
                FROM accounts AS a LEFT JOIN rollup AS r ON r.account_id = a.account_id AND r.rank = 1;
            """,
        },
        """
        db = badges(['ada', 'bo'], [
            (1, 'ada', 'ash', 4, 'grant'), (2, 'ada', 'ash', 4, 'revoke'),
            (3, 'ada', 'zinc', 2, 'grant'), (4, 'ada', 'amber', 3, 'grant'),
        ])
        assert db.execute('SELECT * FROM active_badges ORDER BY account_id, badge').fetchall() == [
            ('ada', 'amber', 3), ('ada', 'zinc', 2)]
        assert db.execute('SELECT * FROM badge_summary ORDER BY account_id').fetchall() == [
            ('ada', 2, 'zinc'), ('bo', 0, None)]
        """,
        """
        db = badges(['elm', 'fir', 'oak'], [
            (1, 'elm', 'gold', 1, 'grant'), (2, 'elm', 'gold', 9, 'grant'),
            (3, 'elm', 'gold', 3, 'revoke'), (4, 'elm', 'Z', 4, 'grant'),
            (5, 'elm', 'a', 4, 'grant'), (6, 'fir', 'retired', 4, 'revoke'),
            (7, 'oak', '', 2, 'revoke'), (8, 'oak', '', 2, 'grant'),
            (9, 'orphan', 'x', 8, 'grant'), (10, 'elm', 'absent', 5, 'revoke'),
        ])
        assert db.execute('SELECT * FROM active_badges ORDER BY account_id, badge').fetchall() == [
            ('elm', 'Z', 4), ('elm', 'a', 4), ('elm', 'gold', 9), ('oak', '', 2)]
        summary = 'SELECT * FROM badge_summary ORDER BY account_id'
        assert db.execute(summary).fetchall() == [('elm', 3, 'Z'), ('fir', 0, None), ('oak', 1, '')]
        db.executemany('INSERT INTO badge_events VALUES (?, ?, ?, ?, ?)', [
            (11, 'elm', 'Z', 4, 'revoke'), (12, 'oak', '', 5, 'revoke'), (13, 'fir', 'new', -2, 'grant'),
        ])
        assert db.execute(summary).fetchall() == [('elm', 2, 'a'), ('fir', 1, 'new'), ('oak', 0, None)]
        """,
    ),
]
