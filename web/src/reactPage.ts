// Turns a React reply (a ```jsx or ```tsx block, often with a ```css block) into one HTML page for the locked preview.
// Sucrase only rewrites the text here; nothing from the reply runs on this page. The code runs inside the preview frame
// (sandboxed without same-origin, no network), which gets React inlined because its CSP blocks loading scripts.
import { transform } from 'sucrase';
import runtimeUrl from './reactRuntime?worker&url';

export type ReplyBlock = { lang?: string; code: string };

const SCRIPT_LANGS = new Set(['jsx', 'tsx', 'js', 'javascript', 'mjs', 'ts', 'typescript']);
const STYLE_LANGS = new Set(['css']);
const TYPED = new Set(['tsx', 'ts', 'typescript']);

// "// App.jsx", "// src/components/Header.tsx" or "/* App.css */" on the first line.
const fileName = (code: string) => /^\s*(?:\/\/|\/\*)\s*([\w@./-]+\.(?:jsx|tsx|mjs|js|ts|css))\b/.exec(code)?.[1];

// Text that would end the inline <script> or <style> early, or open an HTML comment in it.
const forScript = (js: string) => js.replace(/<\/(script)/gi, '<\\/$1').replace(/<!--/g, '<\\!--');
const forStyle = (css: string) => css.replace(/<\/(style)/gi, '<\\/$1');
const escapeHtml = (text: string) => text.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

let runtime: Promise<string> | undefined;
const loadRuntime = () => runtime ??= fetch(runtimeUrl).then(async response => {
  if (!response.ok) throw new Error(`React did not load (HTTP ${response.status}).`);
  return forScript(await response.text());
}).catch(error => { runtime = undefined; throw error; });

const STYLE = `#kani-error{position:fixed;inset:auto 12px 12px 12px;margin:0;padding:12px 14px;max-height:45%;overflow:auto;
white-space:pre-wrap;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;color:#7f1d1d;background:#fef2f2;
border:1px solid #fecaca;border-radius:10px;z-index:2147483647}`;

// Runs inside the preview frame. `files` holds each script block as a CommonJS-style function.
const LOADER = String.raw`(function (files, entry) {
  var kit = globalThis.__kaniReact, React = kit.React, box = null;
  window.React = React;
  function show(error) {
    if (!box) { box = document.createElement('pre'); box.id = 'kani-error'; document.body.appendChild(box); }
    box.textContent = 'The preview hit an error:\n' + String(error && error.message || error);
  }
  addEventListener('error', function (event) { show(event.error || event.message); });
  addEventListener('unhandledrejection', function (event) { show(event.reason); });
  var dom = Object.assign({}, kit.ReactDOM, kit.ReactDOMClient);
  var builtIn = { 'react': React, 'react/jsx-runtime': kit.JSX, 'react/jsx-dev-runtime': kit.JSX, 'react-dom': dom, 'react-dom/client': dom };
  var stem = function (path) { return String(path).split('/').pop().replace(/\.(jsx|tsx|mjs|js|ts)$/, ''); };
  var loaded = {};
  function load(i) {
    if (loaded[i]) return loaded[i].exports;
    var module = loaded[i] = { exports: {} };
    files[i].run(need, module, module.exports, React);
    return module.exports;
  }
  function need(spec) {
    if (Object.prototype.hasOwnProperty.call(builtIn, spec)) return builtIn[spec];
    if (/\.(css|scss|sass|less)$/i.test(spec)) return {};
    if (/\.(png|jpe?g|gif|svg|webp|avif|ico|mp3|mp4)$/i.test(spec)) return { __esModule: true, default: '' };
    if (/^\.{1,2}\//.test(spec)) {
      for (var i = 0; i < files.length; i++) if (files[i].name && stem(files[i].name) === stem(spec)) return load(i);
      throw new Error('The reply has no file for "' + spec + '".');
    }
    throw new Error('This preview has React only, so "' + spec + '" is not available here.');
  }
  try {
    var exported = load(entry);
    if (files[entry].mounts) return;
    var Component = exported.default;
    if (typeof Component !== 'function' && !(Component && Component.$$typeof)) {
      Component = Object.keys(exported).map(function (key) { return exported[key]; })
        .filter(function (value) { return typeof value === 'function' && /^[A-Z]/.test(value.name || ''); })[0];
    }
    if (!Component) throw new Error('Nothing to show: the code does not export a component.');
    kit.ReactDOMClient.createRoot(document.getElementById('root'), { onUncaughtError: show })
      .render(React.createElement(Component));
  } catch (error) { show(error); }
})`;

function page(body: string, css = '') {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">`
    + `<style>${forStyle(css)}</style><style>${STYLE}</style></head><body>${body}</body></html>`;
}

export function errorPage(message: string) {
  return page(`<pre id="kani-error">${escapeHtml(message)}</pre>`);
}

// The page for one script block of a reply (`entry` indexes `blocks`); the reply's other script blocks can be imported
// by name ("./Header") and every CSS block is applied.
export async function reactPage(blocks: ReplyBlock[], entry: number): Promise<string> {
  const css = blocks.filter(b => STYLE_LANGS.has(b.lang?.toLowerCase() || '')).map(b => b.code).join('\n');
  const scripts: string[] = [];
  let at = -1, mountIds = ['root'], mounts = false;
  for (const [i, block] of blocks.entries()) {
    const lang = block.lang?.toLowerCase() || '';
    if (!SCRIPT_LANGS.has(lang)) continue;
    if (i === entry) at = scripts.length;
    const name = fileName(block.code) || `file${i}.${lang}`;
    let run: string;
    try {
      const typed = TYPED.has(lang), markup = lang !== 'ts' && lang !== 'typescript';
      const { code } = transform(block.code, {
        transforms: [...(typed ? ['typescript' as const] : []), ...(markup ? ['jsx' as const] : []), 'imports' as const],
        jsxRuntime: 'automatic', production: true, filePath: name,
      });
      run = `function (require, module, exports, React) {\n${code}\n}`;
    } catch (error) {
      const message = `${name} does not parse: ${(error as Error).message}`;
      if (i === entry) return errorPage(`The preview could not read this code.\n${message}`);
      run = `function () { throw new Error(${JSON.stringify(message)}); }`;
    }
    if (i === entry) {
      mounts = /\b(?:createRoot|hydrateRoot)\s*\(|\bReactDOM\.render\s*\(/.test(block.code);
      const ids = [...block.code.matchAll(/getElementById\(\s*['"]([\w-]+)['"]\s*\)/g)].map(m => m[1]);
      if (mounts && ids.length) mountIds = [...new Set(ids)];
    }
    scripts.push(`{ name: ${JSON.stringify(name)}, mounts: ${i === entry && mounts}, run: ${run} }`);
  }
  if (at < 0) return errorPage('This code block is not a React component.');
  const react = await loadRuntime();
  const roots = mountIds.map(id => `<div id="${escapeHtml(id)}"></div>`).join('');
  return page(`${roots}<script>${react}</script><script>${forScript(`${LOADER}([\n${scripts.join(',\n')}\n], ${at});`)}</script>`, css);
}
