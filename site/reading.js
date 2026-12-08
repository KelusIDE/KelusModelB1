



import { RECIPE_QUERY, recipeAnswer } from './recipes.js';

export const NO_ANSWER = "The search results don't say. Try a more specific search.";
export const SEARCH_CALL = /^SEARCH: ?(\S.{0,299})$/;
const SENTENCE = /(?<=[.!?])\s+(?=[A-Z"(])/;
const WORD = /[a-z0-9]+/g;
const COMMON = new Set(('a an the of in on at to for and or is are was were be by with as from that this it its what who when where which how why '
  + 'do does did tell me about you know explain please kani hey').split(' '));


export const maybeSearch = text => 'SEARCH:'.startsWith(text) || text.startsWith('SEARCH:');

export const spokenAnswer = text => text.replace(/^Searching the web for “[^”]*”…\n\n/, '').replace(/\n\nSources:\n[\s\S]*$/, '').trim();


export function readingPrompt(results, question) {
  return ['Search results:', ...results.map(([title, passage], i) => `[${i + 1}] ${title}: ${passage}`)].join('\n') + `\n\nQuestion: ${question}`;
}

const words = text => (text.toLowerCase().match(WORD) || []).filter(w => !COMMON.has(w));

export function backed(question, answer, results) {
  if (answer.trim() === NO_ANSWER) return true;
  const stem = word => word.length > 4 ? word.replace(/(?:ies|es|s)$/, '') : word;
  const said = words(answer.replace(/\[\d+\]/g, ' ')).map(stem), asked = words(question).map(stem);
  const shown = new Set(words(results.map(([title, passage]) => `${title} ${passage}`).join(' ')).map(stem));
  const cited = [...answer.matchAll(/\[(\d+)\]/g)].map(m => Number(m[1]));
  if (cited.some(n => n < 1 || n > results.length)) return false;
  if (asked.length && !asked.some(w => said.includes(w))) return false;
  const about = n => words(results[n - 1].join(' ')).map(stem);
  if (cited.length && asked.length && !cited.some(n => asked.some(w => about(n).includes(w)))) return false;
  return said.length < 3 || said.filter(w => shown.has(w)).length / said.length >= 0.6;
}


export function selectSentences(results, question, budget = 90) {
  const wanted = new Set(words(question)), trimmed = [];
  for (const [title, text] of results) {

    const sentences = text.split(/\s+/).filter(Boolean).join(' ').split(SENTENCE).map(s => s.trim()).filter(Boolean)
      .map(s => s.split(/\s+/).slice(0, budget).join(' '));
    if (!sentences.length) continue;
    const score = i => (i === 0) * 0.5 + [...new Set(words(sentences[i]))].filter(w => wanted.has(w)).length / Math.sqrt(1 + sentences[i].split(/\s+/).length / 20);
    const scores = sentences.map((_, i) => score(i));
    const keep = new Set();
    let used = 0;
    for (const i of sentences.map((_, i) => i).sort((a, b) => scores[b] - scores[a])) {
      const size = sentences[i].split(/\s+/).length;
      if (used + size > budget && keep.size) continue;
      keep.add(i);
      used += size;
    }
    trimmed.push([title, [...keep].sort((a, b) => a - b).map(i => sentences[i]).join(' ')]);
  }
  return trimmed;
}


const BOILERPLATE = new RegExp(['From (?:Simple English )?Wikipedia, the free encyclopedia', 'Jump to (?:navigation|search)',
  'This article is about [^.]*\\.', 'For other uses, see [^.]*\\.', '"[^"]*" redirects here\\.', 'Coordinates?: [^.]*\\.',
  'Toggle the table of contents', 'Navigation menu', 'Retrieved from [^ ]+'].join('|'), 'gi');


export const cleanText = text => text.replace(BOILERPLATE, ' ').replace(/\s+/g, ' ').trim();






export function groundedQuery(query, question) {

  const stem = word => word.length > 3 && word.endsWith('s') ? word.slice(0, -1) : word;
  const asked = new Set((question.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).map(stem).concat('recipe'));
  const invented = (query.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter(word => word.length >= 3 && !asked.has(stem(word)));
  return invented.length ? question.trim().replace(/[?!.]+$/, '').slice(0, 300) : query;
}



export const READING_CHARACTERS = 1400;


const encyclopedicFirst = sources => [...sources].sort((a, b) => /wikipedia\.org\/wiki\//.test(b.url) - /wikipedia\.org\/wiki\//.test(a.url));

const ENGLISH = new Set('the a an of and to in is are was were for that with as by on or it this from be at which can'.split(' '));

/** Mostly English: Latin letters, and (in longer text) common English words. */
export function looksEnglish(text) {
  const letters = (text.match(/\p{L}/gu) || []).length;
  if (!letters) return false;
  const words = text.toLowerCase().match(/[a-z']+/g) || [];
  const common = words.filter(w => ENGLISH.has(w)).length / Math.max(1, words.length);
  return (text.match(/[A-Za-z]/g) || []).length / letters >= 0.9 && (words.length < 8 || common >= 0.06);
}

/** An English question reads English pages only (other languages confuse the small model), unless none are English. */
export function sameLanguage(sources, question) {
  if (!looksEnglish(question)) return sources;
  const english = sources.filter(s => looksEnglish(s.text.slice(0, 600)));
  return english.length ? english : sources;
}

const DEFINE = /^(?:(?:hey|hi|ok|okay|so|kani)[\s,!.]+)*(?:(?:what|who)(?:'s|’s| is| are| was| were)|define|meaning of|what does)\s+(?:an?\s+|the\s+)?(.+?)(?:\s+(?:mean|stand for))?\s*[?.!]*$/i;
const escapeText = text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/**
 * "what is NIW", "who was Ada Lovelace", "define photosynthesis": the first sentence of a result that defines the term
 * ("NIW (National Interest Waiver) is ...", "National Interest Waiver (NIW) is ..."), with the next one when it is short,
 * as { text, n } (n: the result's number). The page's own words, so nothing is made up.
 */
export function definition(question, sources) {
  const asked = DEFINE.exec(question.trim());
  const term = asked?.[1]?.trim();
  if (!term || term.split(/\s+/).length > 6) return null;
  const t = escapeText(term);
  const opens = new RegExp(`^(?:(?:the|an?)\\s+)?(?:${t}(?:\\s*\\([^)]{1,80}\\))?|[^.?!]{1,80}\\(${t}\\))\\s*,?\\s+(?:is|are|was|were|refers to|means|stands for)\\b`, 'i');
  for (const [i, source] of sources.entries()) {
    const sentences = cleanText(source.text).split(SENTENCE).map(s => s.trim()).filter(Boolean);
    const k = sentences.findIndex(s => opens.test(s));
    if (k < 0) continue;
    let text = sentences[k];
    if (text.split(/\s+/).length < 15 && sentences[k + 1] && !sentences[k + 1].endsWith('?')) text += ' ' + sentences[k + 1];
    const words = text.split(/\s+/);
    text = words.length > 70 ? words.slice(0, 70).join(' ') + '…' : /[.!?…]$/.test(text) ? text : text + '…';
    return { text, n: i + 1 };
  }
  return null;
}

/** The model wrote the results back ("[1] Title: ...") instead of answering. */
export function copiesResults(answer, shown) {
  return answer.split('\n').some(line => {
    const m = /^\s*\[(\d+)\]\s*(.+)$/.exec(line), title = m && shown[Number(m[1]) - 1]?.[0];
    return Boolean(title) && m[2].toLowerCase().startsWith(title.toLowerCase().slice(0, 24));
  });
}

/** The most relevant sentences of the top result, when the model gave nothing usable. */
function bestSentences(shown) {
  const [, text] = shown.find(([, passage]) => passage) || [];
  if (!text) return NO_ANSWER;
  const words = text.split(/\s+/);
  return (words.length > 60 ? words.slice(0, 60).join(' ') + '…' : text) + ' [1]';
}






export async function* searchedAnswer(query, question, { generate, webAnswer, fetcher = fetch, signal, fits = text => text.length <= READING_CHARACTERS }) {
  query = groundedQuery(query, question);
  yield `Searching the web for “${query}”…\n\n`;
  const found = await webAnswer({ mode: 'search', query }, fetcher, signal);
  const listed = source => `[${source.n}] ${source.title} — ${source.url}`;
  if (RECIPE_QUERY.test(query)) {

    const results = (found.sources || []).filter(s => s.text && s.url).slice(0, 5).map((s, i) => ({ ...s, n: i + 1 }));
    const card = recipeAnswer(query, results);
    if (card) {
      yield card + '\n\nSources:\n' + results.map(listed).join('\n');
      return;
    }
  }
  const readable = (found.sources || []).filter(s => s.text && s.url);
  const sources = encyclopedicFirst(sameLanguage(readable, question)).slice(0, 3).map(s => ({ ...s, text: cleanText(s.text).replace(/\uFFFD/g, '') }));
  if (!sources.length) { yield found.text || 'Web search found nothing for that. Try other words.'; return; }
  const listing = '\n\nSources:\n' + sources.map((s, i) => `[${i + 1}] ${s.title} — ${s.url}`).join('\n');
  const defined = definition(question, sources);
  if (defined) {
    yield `${defined.text} [${defined.n}]`;
    yield listing;
    return;
  }


  let prompt, shown;
  for (const budget of [90, 60, 40, 25, 15, 8, 4, 2, 1]) {
    shown = selectSentences(sources.map(s => [s.title, s.text]), question.slice(0, 300), budget);
    prompt = readingPrompt(shown, question.slice(0, 300));
    if (fits(prompt)) break;
  }
  let answer = '';
  for await (const piece of generate([{ role: 'user', content: prompt }])) answer += piece;
  answer = answer.replace(/\uFFFD/g, '').trim();  // a character cut by the token limit
  if (!answer || copiesResults(answer, shown)) answer = bestSentences(shown);
  yield backed(`${question} ${query}`, answer, shown) ? answer : NO_ANSWER;
  yield listing;
}
