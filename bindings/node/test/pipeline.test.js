import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Engine, initModel, RaiError } from '../index.js';

test('JavaScript pipeline runs as a task', async () => {
  const p = join(mkdtempSync(join(tmpdir(), 'rai-node-pipe-')), 'm.rai');
  initModel(p, 'tiny-omni', 4);
  const e = new Engine({ device: { mode: 'cpu' } });
  e.loadModel('main', p);
  e.registerPipeline('js_bot', (ctx, req) => {
    const h = ctx.hidden('Goal: {goal}', req);
    const [score] = ctx.head('rerank_head', h);
    const lp = ctx.logprob(' jump', 'Goal: {goal}', req);
    ctx.emit({ type: 'progress' });
    return { score, lp: lp.logprob, goal: req.goal };
  });
  const events = [];
  const out = await e.run('js_bot', { goal: 'maison' }, (ev) => { events.push(ev); return true; });
  assert.equal(out.goal, 'maison');
  assert.ok(out.lp < 0);
  assert.deepEqual(events, [{ type: 'progress' }]);
  e.registerPipeline('boom', () => { throw new Error('kaput'); });
  await assert.rejects(e.run('boom', {}), (err) => err instanceof RaiError && err.message.includes('kaput'));
  e.close();
});
