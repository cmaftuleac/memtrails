/** The script behind the terminal clip in the README (docs/media/demo.gif): add, search, consolidate, explore.
 *  Adding and searching need nothing but this machine; consolidation (and so the concept graph explore walks) needs a
 *  language model: MEMTRAILS_MODEL and an API key, see the README's "Language models".
 *  npx tsx docs/media/demo.ts */
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openMemory } from '../../src/index.js';

const memory = await openMemory({ home: mkdtempSync(join(tmpdir(), 'memtrails-demo-')) });
const dim = (s: string): string => `\x1b[2m${s}\x1b[0m`;
const bold = (s: string): string => `\x1b[1m${s}\x1b[0m`;
const cut = (s: string, n: number): string => (s.length > n ? `${s.slice(0, n - 1).trimEnd()}…` : s);

// A community garden's mail, notes and chat (invented).
const a = await memory.add([
  { id: 'mail-12', kind: 'email', author: 'Mara', title: 'Greenhouse heater', at: '2026-03-04',
    text: 'The heater in greenhouse 2 tripped breaker B3 on Tuesday night. The seedlings on the top shelf froze.' },
  { id: 'note-4', kind: 'note', title: 'Shed panel', at: '2026-02-10',
    text: 'Breaker B3 in the shed panel feeds both greenhouse 2 and the shed fridge.' },
  { id: 'note-6', kind: 'note', title: 'Seed order', at: '2026-02-20',
    text: 'Ordered basil, two kinds of tomato and dwarf beans. Delivery expected mid-March.' },
  { id: 'msg-31', kind: 'message', author: 'Leo', title: 'Shed fridge', at: '2026-03-06',
    text: 'The shed fridge was warm this morning: no power since Tuesday night. The milk for the open day went off.' },
]);
const c = await memory.addConversation({ id: 'chat-3', at: '2026-03-01', turns: [
  { role: 'user', text: 'Who waters the beds this weekend?' },
  { role: 'assistant', text: 'Leo on Saturday and Priya on Sunday, as on the volunteer rota.' },
] });
console.log(`${bold('add')}          ${a.added + c.added} records ${dim('— searchable at once, on this machine')}`);

const q = 'why did the young plants die?';
const [hit] = (await memory.searchText({ query: q, limit: 1 })).split('\n');
console.log(`\n${bold('searchText')}   "${q}"`);
console.log(`  ${cut(hit!.replace(/ \(email .*$/, ''), 88)}`);

await memory.consolidate();
console.log(`\n${bold('consolidate')}  ${memory.stats().items} things learned ${dim('— a language model reads each thread once')}`);

const [top] = await memory.search({ query: q, limit: 1, kinds: ['observation', 'fact'] });
const ex = await memory.explore({ from: [top!.id], limit: 6 });
console.log(`\n${bold('explore')}      from "${cut(top!.title, 68)}"`);
for (const it of ex.related) {
  const how = it.via.replace(/^(shares "[^"]*").*/, '$1');
  console.log(`  → ${cut(it.title, 84 - how.length)} ${dim(`(${how})`)}`);
}
console.log(`  ${dim(`concepts: ${ex.concepts.slice(0, 5).join(' · ')}`)}`);

await memory.close();
