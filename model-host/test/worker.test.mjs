import test from 'node:test';
import assert from 'node:assert/strict';
import { serve } from '../index.ts';
import assets from '../assets.json' with { type: 'json' };
import catalog from '../catalog.json' with { type: 'json' };

test('specialist assets require the pinned digest and exact allowlisted filename', async () => {
  const asset = assets['ort-webgpu-1-31-dev'];
  const url = `https://models.example/assets/ort-webgpu-1-31-dev/${asset.sha256}/${asset.filename}`;
  const noNetwork = () => { throw new Error('No network expected'); };
  for (const invalid of [url.replace(asset.sha256, '0'.repeat(64)), url.replace(asset.filename, 'other.wasm'), url + '?url=https://evil.example']) {
    assert.equal((await serve(new Request(invalid), noNetwork)).status, 404);
  }
  const head = await serve(new Request(url, { method: 'HEAD' }), noNetwork);
  assert.equal(head.status, 200);
  assert.equal(head.headers.get('Content-Type'), 'application/wasm');
  assert.equal(head.headers.get('Content-Length'), String(asset.bytes));
  const response = await serve(new Request(url, { headers: { Range: 'bytes=0-3', Authorization: 'private' } }), async (target, options) => {
    assert.equal(target, `https://github.com/${catalog.repository}/releases/download/${asset.tag}/${asset.asset}`);
    assert.equal(options.headers.Authorization, undefined);
    assert.equal(options.headers.Range, 'bytes=0-3');
    return new Response(Uint8Array.of(0,97,115,109), {status:206,headers:{'Content-Length':'4','Content-Range':`bytes 0-3/${asset.bytes}`}});
  });
  assert.equal(response.status,206);
  assert.equal(response.headers.get('Access-Control-Allow-Origin'), '*');
  assert.deepEqual([...new Uint8Array(await response.arrayBuffer())],[0,97,115,109]);
});

test('a GitHub hiccup is retried from the release link, but not forever', async () => {
  const asset = assets['ort-webgpu-1-31-dev'];
  const url = `https://models.example/assets/ort-webgpu-1-31-dev/${asset.sha256}/${asset.filename}`;
  const release = `https://github.com/${catalog.repository}/releases/download/${asset.tag}/${asset.asset}`;
  const range = { headers: { Range: 'bytes=0-3' } };
  const ok = () => new Response(Uint8Array.of(0, 97, 115, 109), { status: 206, headers: { 'Content-Length': '4', 'Content-Range': `bytes 0-3/${asset.bytes}` } });
  let calls = [];
  const flaky = await serve(new Request(url, range), async target => {
    calls.push(target);
    if (calls.length === 1) return new Response(null, { status: 302, headers: { Location: 'https://release-assets.githubusercontent.com/x' } });
    if (calls.length === 2) return new Response('GitHub is having trouble', { status: 503 });
    return ok();
  });
  assert.equal(flaky.status, 206);
  assert.deepEqual(calls, [release, 'https://release-assets.githubusercontent.com/x', release]);
  calls = [];
  const down = await serve(new Request(url, range), async target => { calls.push(target); return new Response('down', { status: 500 }); });
  assert.equal(down.status, 502);
  assert.equal(calls.length, 3);
  calls = [];
  const missing = await serve(new Request(url, range), async target => { calls.push(target); return new Response('no', { status: 404 }); });
  assert.equal(missing.status, 502);
  assert.equal(calls.length, 1);
});
