import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Engine, initModel, RaiError, version } from '../index.js';

test('engine runs and streams', async () => {
  assert.ok(version());
  const p = join(mkdtempSync(join(tmpdir(), 'rai-node-')), 'm.rai');
  initModel(p, 'tiny-omni', 2);
  const e = new Engine({ device: { mode: 'cpu' } });
  e.loadModel('main', p);
  let n = 0;
  const out = await e.run('completion', { prompt: 'node', max_tokens: 5, seed: 1 }, () => { n++; return true; });
  assert.equal(out.task, 'completion');
  const events = [];
  for await (const ev of e.stream('completion', { prompt: 'x', max_tokens: 3, seed: 2 })) events.push(ev);
  assert.equal(events.at(-1).type, 'result');
  await assert.rejects(e.run('nope', {}), (err) => err instanceof RaiError && err.code === 'not_found');
  e.close();
});
