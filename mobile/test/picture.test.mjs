import test from 'node:test';
import assert from 'node:assert/strict';
import { runPicture, validatePicture, imagePlacement, MAX_PICTURE_BYTES } from '../src/picture-job.mjs';
import { completedContext, storable } from '../src/history.mjs';
import { toRemote, fromRemote } from '../src/sync.mjs';

const file = new Blob(['image'], { type: 'image/png' });
test('image question uses question weights and pixels directly, preserving the whole image', async () => {
  const events = [], pixels = new Uint8Array(160 * 160 * 3);
  await runPicture({ id: 'qa', file, question: 'Which bar is tallest?' }, {
    send: event => events.push(event),
    load: async (base, progress) => {
      assert.equal(base, 'models/aspectus-vqa-1/'); progress(51);
      return { config: { image_size: 160 }, answer: (p, q) => { assert.equal(p, pixels); assert.equal(q, 'Which bar is tallest?'); return ' C '; }, look: () => assert.fail('must not substitute captions') };
    },
    decode: async (input, size, fit) => { assert.equal(input, file); assert.equal(size, 160); assert.equal(fit, 'contain'); return pixels; },
  });
  assert.equal(events.filter(e => e.type === 'status')[1].progress, 51);
  assert.deepEqual(events.at(-1), { type: 'result', id: 'qa', text: 'C', source: 'picture_answer' });
});

test('an image without a question uses the separate caption checkpoint', async () => {
  const events = [];
  await runPicture({ id: 'caption', file, question: '' }, {
    send: event => events.push(event),
    load: async base => { assert.equal(base, 'models/aspectus-2/'); return { config: { image_size: 160 }, look: () => ({ description: 'A dog.' }), answer: () => assert.fail() }; },
    decode: async (_, __, fit) => { assert.equal(fit, 'cover'); return new Uint8Array(); },
  });
  assert.deepEqual(events.at(-1), { type: 'result', id: 'caption', text: 'A dog.', source: 'picture' });
});

test('bad inputs and failed downloads never produce a fabricated answer', async () => {
  assert.throws(() => validatePicture(new Blob(['x'], { type: 'image/svg+xml' })), /PNG/);
  assert.throws(() => validatePicture(new Blob([new Uint8Array(MAX_PICTURE_BYTES + 1)], { type: 'image/png' })), /8 MB/);
  for (const reason of ['offline', 'Model weights failed verification.']) {
    const events = [];
    await runPicture({ id: 'bad', file, question: 'What color?' }, { send: event => events.push(event), load: async () => { throw Error(reason); }, decode: () => assert.fail() });
    assert.equal(events.at(-1).type, 'error'); assert.equal(events.at(-1).error, reason);
    assert.ok(!events.some(event => event.type === 'result'));
  }
});

test('wide and tall questions retain all pixels with padding', () => {
  assert.deepEqual(imagePlacement(400, 200, 160, 'contain'), [0, 40, 160, 80]);
  assert.deepEqual(imagePlacement(200, 400, 160, 'contain'), [40, 0, 80, 160]);
  assert.deepEqual(imagePlacement(400, 200, 160, 'cover'), [-80, 0, 320, 160]);
});

test('images stay out of disk and account history, and image answers do not become text-model context', () => {
  const messages = [
    { id: 'u', role: 'user', content: '[Image] Which bar?', image: 'data:image/jpeg;base64,private', status: 'complete' },
    { id: 'a', role: 'assistant', content: 'C', source: 'picture_answer', status: 'complete' },
    { id: 'u2', role: 'user', content: 'Hello', status: 'complete' },
    { id: 'a2', role: 'assistant', content: 'Hi', source: 'model', status: 'complete' },
  ];
  const chat = { id: 'chat', title: 'Image', updated: 1, model: 'Kani', messages };
  assert.ok(!JSON.stringify(storable([chat])).includes('data:image'));
  assert.ok(!JSON.stringify(toRemote(chat)).includes('data:image'));
  assert.deepEqual(completedContext(messages).map(m => m.content), ['Hello', 'Hi']);
  const synced = fromRemote({ ...toRemote(chat), updated: 2 });
  assert.deepEqual(completedContext(synced.messages).map(m => m.content), ['Hello', 'Hi']);
  assert.equal(messages[0].image, 'data:image/jpeg;base64,private');
});
