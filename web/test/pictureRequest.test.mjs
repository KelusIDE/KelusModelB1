import assert from 'node:assert/strict';
import test from 'node:test';
import { pictureRequest, pictureSubject } from '../src/pictureRequest.mjs';

test('picture requests in many wordings go to Kani Pixels', () => {
  const cases = {
    'generate an image of a cat': 'a cat', 'make img of a red car': 'a red car', 'img of a sunset': 'a sunset',
    'generate img: a castle': 'a castle', 'image of a beach': 'a beach', 'picture: snowy mountain': 'a snowy mountain',
    'paint a boat': 'a boat', 'draw a lake': 'a lake', '/draw a bus': 'a bus', '/image a tree': 'a tree',
    'give me a pic of space': 'space', 'i want an image of a horse': 'a horse', 'make a banana image': 'a banana',
    'can you make a photo of a city at night': 'a city at night', 'make me a wallpaper of the ocean': 'the ocean',
    'picture of my dog please': 'my dog', 'get me an image of the moon': 'the moon',
  };
  for (const [text, subject] of Object.entries(cases)) assert.equal(pictureRequest(text), subject, text);
});

test('questions and other requests stay with the chat model', () => {
  for (const text of ['what is an image file', 'how do I make an image smaller', 'make an image of a website for my bakery',
    'give me a list of fruits', 'make me a sandwich', 'send me the code', 'show me how to sort a list', 'draw me something',
    'i want a picture', 'image', 'make an svg of a cat', 'draw a 3d cube', 'hello']) {
    assert.equal(pictureRequest(text), null, text);
  }
});

test('image mode draws any message, trimming request words', () => {
  assert.equal(pictureSubject('a cozy cabin in snow'), 'a cozy cabin in snow');
  assert.equal(pictureSubject('draw a lake'), 'a lake');
  assert.equal(pictureSubject('make img of a red car.'), 'a red car');
  assert.equal(pictureSubject('   '), null);
});
