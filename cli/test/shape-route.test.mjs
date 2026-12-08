import test from 'node:test';
import assert from 'node:assert/strict';
import { wantsShape } from '../../web/src/shape/route.mjs';
import { spacedNames } from '../../web/src/shape/wording.mjs';

const asks = text => wantsShape(spacedNames(text));

test('a lamp goes to Kani Shape as the lantern it knows; lamp shades stay lamp shades', () => {
  assert.equal(spacedNames('make a lamp'), 'make a lantern');
  assert.equal(spacedNames('make me two desk lamps'), 'make me two lanterns');
  assert.equal(spacedNames('make a lamp shade'), 'make a lamp shade');
  assert.equal(spacedNames('make a pendant lamp shade'), 'make a pendant lamp shade');
  assert.equal(spacedNames('make a lampshade'), 'make a lampshade');
  assert.equal(spacedNames('make a sign that says "lamp"'), 'make a sign that says "lamp"');
  assert.ok(asks('make a lamp'));
  assert.ok(asks('can you build a table lamp'));
  assert.ok(asks('make a lamp shade'));
});

test('questions and writing about lamps stay with the chat model', () => {
  assert.ok(!asks('how do I make a lamp'));
  assert.ok(!asks('what is a lava lamp'));
  assert.ok(!asks('write a poem about a lamp'));
  assert.ok(!asks('turn on the lamp'));
  assert.ok(asks('make a mug'), 'known names still work');
  assert.equal(spacedNames('make a nametag'), 'make a name tag');
});
