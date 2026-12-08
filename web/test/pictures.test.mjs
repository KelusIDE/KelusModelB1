import test from 'node:test';
import assert from 'node:assert/strict';
import { pictureRoute, QUESTION_LIMITS } from '../src/pictureRoute.mjs';

test('visual questions use the VQA checkpoint instead of the caption model', () => {
  for (const prompt of ['Which bar is tallest?', 'How many shapes?', 'Solve the problem in the image.', 'Read the word.']) {
    assert.deepEqual(pictureRoute(prompt), { question: true, base: 'models/aspectus-vqa-1/', source: 'picture_answer' });
  }
  assert.match(QUESTION_LIMITS, /Reading, counting and arithmetic are unreliable/);
});

test('descriptions and file inspection retain the original caption checkpoint', () => {
  for (const prompt of ['', '   ', 'Describe this in detail.', 'please caption this', ' What is in this image? ', 'what do you see']) {
    assert.deepEqual(pictureRoute(prompt), { question: false, base: 'models/aspectus-2/', source: 'picture' });
  }
  assert.equal(pictureRoute('Inspect file metadata', true).question, false);
});
