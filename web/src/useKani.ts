import { useCallback, useEffect, useRef, useState } from 'react';
import {
  PLACES_CALL, SEARCH_CALL, browserLocation, findWeather, storedWeatherUnit, weatherPhrase, weatherRequest, weatherText, extractSvg, findPlaces, gpuModel, loadAccount, loadModel, maybePlaces, maybeSearch, placesPhrase, placesReply, placesSummary,
  prepareAttachments, prepareReply, searchedAnswer, spokenAnswer, isInspection, loadPictureModel, picturePixels,
  svgPrompt, svgRequest, webAnswer, webRequest, setLookupToken,
  type Account, type Attachment, type GpuModel, type Model, type PictureModel, type PlacesResult, type PreparedFiles, type WeatherResult, type Role, type SavedChat, type StoredTurn, type Turn, type User,
} from './engine';
import type { TutorNote } from './English';
import { asksForSize, resizedShape } from './shape/followUp.mjs';
import { isShapeReply, wantsShape } from './shape/route.mjs';
import { spacedNames } from './shape/wording.mjs';
import { withAskedWord } from './shape/names.mjs';
import type { SpokenWord } from './voice';
import { pictureRoute, QUESTION_LIMITS } from './pictureRoute.mjs';
import { pictureRequest, pictureSubject } from './pictureRequest.mjs';
import { promptProblem } from './pixelsPrompt.mjs';
import { drawPicture, pixelsLabel } from './pixelsClient';

export const LABELS: Record<string, string> = {
  local_clock: 'LOCAL CLOCK', local_calculator: 'LOCAL CALCULATOR', web: 'WEB · WIKIPEDIA', web_search: 'WEB SEARCH',
  file_analysis: 'LOCAL FILE INSPECTION', picture: 'KANI ASPECTUS · PICTURE', picture_answer: 'KANI ASPECTUS · VISUAL ANSWER (EXPERIMENTAL)', document: 'FROM YOUR PDF', crisis_support: 'SUPPORT · FIXED SAFETY MESSAGE', places: 'PLACES SEARCH', weather: 'WEATHER · OPENWEATHER', pixels: 'KANI PIXELS V4 · PICTURE (EXPERIMENTAL)',
};

export const labelFor = (source: string, model: string) =>
  LABELS[source] || (source === 'model_web' ? `${model} · searched the web` : model).toUpperCase();
export const HINT = 'Enter to send · Shift + Enter for a new line · Temperature 0 gives repeatable answers';



export const MODELS = [
  { id: 'otter-4-13', name: 'Kani Otter 4.13', base: 'models/otter-4-13/', helper: 'models/shape-2/',
    about: 'Newest and smartest: bigger (306M), knows more facts, less emotional. Also makes colored 3D models for games ("make me a red cartoon plane") · 307 MB, 3D adds 20 MB on first use' },
  { id: 'otter-4-12', name: 'Kani Otter 4.12', base: 'models/otter-4-12/', helper: 'models/shape-2/',
    about: 'Previous chat model, smaller and faster to load. Also makes 3D models · 206 MB' },
  { id: 'multilingual-8-v1', name: 'Kani Multilingual 8 (experimental)', base: 'models/multilingual-8-v1/', about: 'English, Korean, Japanese, Chinese, Spanish, French, German and Portuguese pilot. Can repeat or answer incorrectly; fluency unverified · 206 MB' },
  { id: 'shape-2', name: 'Kani Shape 2', base: 'models/shape-2/', about: 'Colored 3D models for games: GLB with PBR materials, or STL for printing. Cartoon planes, cars, chests, potions, food, buildings and more · 20 MB' },
  { id: 'shape-1', name: 'Kani Shape 1', base: 'models/shape-1/', about: 'Previous 3D model: uncolored STL for printing (mugs, gears, stands, toys) · 20 MB' },
  { id: 'otter-4-3', name: 'Kani Otter 4.3', base: 'models/otter-4-3/', about: 'Faster to load · 89 MB' },
  { id: 'big-v2', name: 'Big Kani v2 (experimental)', base: 'models/big-v2/', about: 'Experimental, 205.6M parameters · 206 MB' },
  { id: 'cide-qwen-v1', name: 'Cide Qwen (experimental)', base: 'models/cide-qwen-v1/', engine: 'qwen', about: 'Qwen2.5-Coder 1.5B fine-tuned by Kelus for coding. Requires WebGPU with FP16 support · 877 MB on first use' },
  { id: 'cide-5-1', name: 'Cide 5.1', base: 'models/cide-5-1/', about: 'Newest coder: bigger (306M). Websites with the features you ask for, big pages, Python, 19 languages, React and terminal commands. Kel programs are often wrong · 307 MB' },
  { id: 'cide-4-5', name: 'Cide 4.5', base: 'models/cide-4-5/', about: 'Previous coder, smaller and faster to load · 206 MB' },
  { id: 'cide-4-3', name: 'Cide 4.3', base: 'models/cide-4-3/', about: 'Older coder · 206 MB' },
  { id: 'cide-4-2', name: 'Cide 4.2', base: 'models/cide-4-2/', about: 'Older coder · 206 MB' },
  { id: 'cide-4-1', name: 'Cide 4.1', base: 'models/cide-4-1/', about: 'Older coder · 206 MB' },
  { id: 'cide-3', name: 'Cide 3', base: 'models/cide-3/', about: 'Older coder · 206 MB' },
  { id: 'cide-2', name: 'Cide 2', base: 'models/cide-2/', about: 'Shorter code, faster to load · 89 MB' },
  { id: 'seal-3', name: 'Kani Seal 3', base: 'model/', about: 'Smaller and quicker · 35 MB' },
] as const;
export type ModelId = typeof MODELS[number]['id'];
const MODEL_KEY = 'kani-model';
const savedModel = (): ModelId => {
  try {
    const id = localStorage.getItem(MODEL_KEY);
    return MODELS.find(m => m.id === id)?.id ?? MODELS[0].id;
  } catch { return MODELS[0].id; }
};


export interface Item { id: string; role: Role; content: string; source: string; receipt?: string; done: boolean; by?: string; places?: PlacesResult; weather?: WeatherResult; picture?: { url: string; prompt: string; seed: number; width: number; height: number };
  note?: TutorNote; heard?: SpokenWord[] }
// English practice: the tutor's note and the spoken words go on the user's message; onReply gets the finished reply (to read it aloud).
export interface SendExtras { note?: TutorNote; heard?: SpokenWord[]; onReply?: (reply: string, source: string) => void; picture?: boolean }
interface TranscriptTurn extends StoredTurn { excludeFromContext?: boolean }



const channel = new MessageChannel();
// Kani Aspectus, the picture describer (site/aspectus.js; files from kelus/export_aspectus.py).
// Kani Aspectus 2 weights are pinned in the model host catalog.
// "What is in this picture?" and the like: the description is the answer.
const nextFrame = () => new Promise<void>(resolve => {
  if (!document.hidden) { requestAnimationFrame(() => resolve()); return; }
  channel.port1.onmessage = () => resolve();
  channel.port2.postMessage(null);
});
const plain = (messages: StoredTurn[]): TranscriptTurn[] =>
  messages.map(({ role, content, source }) => source ? { role, content, source } : { role, content });
const toItems = (turns: TranscriptTurn[]): Item[] =>
  turns.map(turn => ({ id: crypto.randomUUID(), role: turn.role, content: turn.content, source: turn.source || 'model', done: true }));
export const hasSvg = (reply: string) => { try { extractSvg(reply); return true; } catch { return false; } };
const message = (error: unknown) => (error as Error)?.message || String(error);


export function useKani(onNewChat: () => void) {
  const [modelId, setModelId] = useState<ModelId>(savedModel);
  const [model, setModel] = useState<Model | null>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'failed'>('loading');
  const [engine, setEngine] = useState('');
  const [items, setItems] = useState<Item[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [info, setInfo] = useState(HINT);
  const [updateAvailable, setUpdateAvailable] = useState(false);
  const [account, setAccount] = useState<Account | null>(null);
  const [accountState, setAccountState] = useState<'loading' | 'ready' | 'unavailable'>('loading');
  const [user, setUser] = useState<User | null>(null);
  const [savedChats, setSavedChats] = useState<SavedChat[]>([]);
  const [chatId, setChatId] = useState<string>(() => crypto.randomUUID());


  const transcript = useRef<TranscriptTurn[]>([]);
  const refs = useRef({ model: null as Model | null, coding: false, shaping: false, lastAskOnly: false,
    helper: null as string | null, shaper: null as Promise<Model> | null, pictures: {} as Record<string, Promise<PictureModel> | undefined>, busy: false, stopped: false, aborter: null as AbortController | null,
    chatId, saved: false, private: false, account: null as Account | null, user: null as User | null,
    stopWatchingChats: null as null | (() => void), onNewChat });
  refs.current.onNewChat = onNewChat;

  const startChat = useCallback((messages: StoredTurn[] = [], id: string = crypto.randomUUID(), saved = false) => {
    const r = refs.current;
    if (r.busy) return;
    r.onNewChat(); r.private = false;
    transcript.current = plain(messages); r.chatId = id; r.saved = saved;
    setChatId(id); setItems(toItems(transcript.current)); setError('');
  }, []);

  const persist = useCallback(async () => {
    const r = refs.current;
    if (r.private || !r.account || !r.user || !transcript.current.length) return;

    const created = r.saved; r.saved = true;
    try {
      await r.account.saveChat(r.user.uid, r.chatId, transcript.current, { created, model: r.model?.manifest.name });
    } catch (failure) {
      r.saved = created;
      setError('This chat was not saved: ' + r.account.friendlyError(failure));
    }
  }, []);

  const send = useCallback(async (raw: string, attached: Attachment[], temperatureSetting: number, extras: SendExtras = {}): Promise<boolean> => {
    const r = refs.current, chat = r.model;
    if (r.busy || !chat || (!raw.trim() && !attached.length)) return false;
    const withFiles = attached.length > 0;
    const prompt = raw.trim() || 'Analyze these files.';
    // With a 3D helper, a request for an object (or a new size for the last one) goes to Kani Shape 1 and everything else to the chat model.
    // A request for a picture ("make a banana image", "draw a lake") goes to Kani Pixels v4 on WebGPU, not to a text model.
    // Image mode (the Image button) draws every message, whichever model is chosen.
    const drawAsk = withFiles ? null : extras.picture ? pictureSubject(prompt) : !r.coding && !r.shaping ? pictureRequest(prompt) : null;
    const afterShape = isShapeReply(transcript.current[transcript.current.length - 1]?.content ?? '');
    const handOff = !drawAsk && Boolean(r.helper) && !withFiles && (wantsShape(spacedNames(prompt), afterShape) || (afterShape && asksForSize(prompt)));
    const shaping = r.shaping || handOff, coding = r.coding || handOff;
    // Weather questions go to OpenWeather (through the search Worker), not to the model.
    const weatherAsk = !withFiles && !shaping && !coding && !drawAsk ? weatherRequest(prompt) : null;
    let model: Model = chat;
    let fileTurn: PreparedFiles | undefined;
    try { if (withFiles) fileTurn = prepareAttachments(prompt, attached, model.tokenizer, model.config.context, model.config.context >= 1024 ? 768 : 240); }
    catch (failure) { setError(message(failure)); return false; }
    if (withFiles) r.private = true;
    r.busy = true; r.stopped = false; setBusy(true); setError('');
    const shown = prompt + (withFiles ? '\nAttached: ' + attached.map(f => f.name).join(', ') : '');
    const replyId = crypto.randomUUID();
    setItems(previous => [...previous,
      { id: crypto.randomUUID(), role: 'user', content: shown, source: 'model', done: true, note: extras.note, heard: extras.heard },
      { id: replyId, role: 'assistant', content: '', source: 'model', done: false, by: model.manifest.name }]);
    const update = (patch: Partial<Item>) => setItems(previous => previous.map(item => item.id === replyId ? { ...item, ...patch } : item));
    transcript.current.push({ role: 'user', content: shown, excludeFromContext: withFiles });
    let reply = '', source = 'model', saved = '';
    const started = performance.now();
    try {
      // Its 3D part (Kani Shape 1, 20 MB) downloads the first time someone asks for an object, and runs on the CPU so it never shares the GPU.
      if (handOff) {
        if (!r.shaper) {
          update({ content: 'Getting 3D ready…' });
          const helper = r.helper!, shaper = loadModel(helper);
          r.shaper = shaper;
          shaper.catch(() => { if (refs.current.shaper === shaper) refs.current.shaper = null; });
        }
        model = await r.shaper;
        update({ content: '' });
      }
      // A shape program is numbers that must add up, so random picks only break it.
      const temperature = shaping ? 0 : Math.min(2, Math.max(0, temperatureSetting || 0));
      const images = attached.filter(f => f.kind === 'image' && f.blob);
      let seen = '', imageAnswer = '';
      const picture = pictureRoute(prompt, isInspection(prompt));
      const askingImage = images.length > 0 && picture.question;
      if (images.length) {
        update({ content: r.pictures[picture.base] ? 'Looking at the picture…' : 'Downloading Aspectus (200 MB, first use)…', source: picture.source });
        if (!r.pictures[picture.base]) {
          const loading = loadPictureModel(picture.base);
          r.pictures[picture.base] = loading;
          loading.catch(() => { if (refs.current.pictures[picture.base] === loading) delete refs.current.pictures[picture.base]; });
        }
        try {
          const describer = await r.pictures[picture.base]!;
          update({ content: 'Looking at the picture…' });
          await nextFrame();
          if (askingImage) {
            imageAnswer = images.length !== 1 ? 'Attach one image at a time when asking an image question.' : describer.config.question_format === 'question-answer-v1'
              ? describer.answer(await picturePixels(images[0].blob!, describer.config.image_size, 'contain'), prompt, { maxTokens: 110 }).trim() || 'Aspectus did not produce an answer. Try a clearer image or paste the question as text.'
              : 'This Aspectus checkpoint can describe pictures, but it has not learned to answer image questions or read worksheets yet. Paste the question as text to ask Kani directly.';
          }
          const style = /\b(?:in detail|detailed|details|every ?thing|fully|carefully)\b/i.test(prompt) ? 'detailed' : 'caption';
          const lines: string[] = [];
          for (const f of imageAnswer ? [] : images) {
            const result = describer.look(await picturePixels(f.blob!, describer.config.image_size), { style, beam: 5 });
            const things = result.things.length ? ` (Things it sees: ${result.things.map(t => t.name.toLowerCase()).join(', ')}.)` : '';
            lines.push(`${images.length > 1 ? f.name + ': ' : ''}${result.description.trim()}${things}`);
            await nextFrame();
          }
          seen = lines.join('\n\n');
        } catch (error) {
          seen = '';
          if (askingImage) imageAnswer = `I could not answer from this image. ${(error as Error).message || 'Try again.'}`;
        }
      }
      const describeOnly = Boolean(seen) && Boolean(fileTurn?.helper) && !picture.question;
      if (seen && !describeOnly && fileTurn) {
        const picture = `Picture${images.length > 1 ? 's' : ''}, as Kani Aspectus described ${images.length > 1 ? 'them' : 'it'} (it can be wrong):\n${seen}`;
        fileTurn = fileTurn.helper ? { helper: false, text: `${picture}\n\nQuestion: ${prompt}`, receipt: 'Picture described on this device by Kani Aspectus; the pixels stay local.' }
          : { ...fileTurn, text: `${picture}\n\n${fileTurn.text}` };
      }
      // A searched answer goes back to the model as the answer alone, without the search line and the sources.
      let context: Turn[] = transcript.current.filter(turn => !turn.excludeFromContext).slice(-15)
        .map(({ role, content, source }) => ({ role, content: source === 'model_web' ? spokenAnswer(content) : content }));
      if (fileTurn) context = [{ role: 'user', content: fileTurn.text }];
      // Cide 4.2 and older learned from single requests: an earlier page in the chat derails the next ask, so they see only the latest.
      else if (r.lastAskOnly) context = context.slice(-1);
      // Otter never learned shape programs: earlier 3D requests and their programs stay out of what it reads.
      else if (r.helper && !shaping) context = context.filter((turn, i, all) => !isShapeReply(turn.role === 'assistant' ? turn.content : all[i + 1]?.role === 'assistant' ? all[i + 1].content : ''));
      // Kani Shape learned from single requests, and an earlier object derails the next ask (a gear after a cat gave a smaller cat).
      const resized = shaping && !withFiles ? resizedShape(context) : null;
      if (shaping) context = context.slice(-1).map(turn => turn.role === 'user' ? { ...turn, content: spacedNames(turn.content) } : turn);
      if (context[0]?.role !== 'user') context = context.slice(1);
      const drawing = withFiles || shaping ? null : svgRequest(context[context.length - 1].content);
      if (drawing) context = [{ role: 'user', content: svgPrompt(drawing) }];
      const maxTokens = coding ? Math.min(4096, model.config.context) : shaping && model.config.context >= 2048 ? 1400 : model.config.context >= 1024 ? 768 : drawing ? Math.min(512, model.config.context) : 240;
      const online = withFiles || shaping || drawAsk ? null : webRequest(prompt);
      const { retained, omitted, tool } = drawAsk || imageAnswer || weatherAsk || online || resized || describeOnly || fileTurn?.helper ? { retained: [], omitted: 0, tool: null } : prepareReply(model, context, maxTokens);
      if (drawAsk) {
        source = 'pixels';
        const problem = promptProblem(drawAsk);
        if (problem) reply = problem;
        else {
          r.aborter = new AbortController();
          update({ content: pixelsLabel({ phase: 'prepare', current: 0, total: 1 }), source });
          const drawn = await drawPicture(drawAsk, progress => update({ content: pixelsLabel(progress) }), r.aborter.signal);
          const url = URL.createObjectURL(drawn.blob);
          reply = `Here is a ${drawn.width} × ${drawn.height} picture of “${drawn.prompt}”, drawn on this device by Kani Pixels v4 and enlarged by Kelus’s own upscalers. It is experimental: scenes, landscapes and colors come out best; food, animals, faces and text are often smudges. For more control, open Images.`;
          update({ content: reply, picture: { url, prompt: drawn.prompt, seed: drawn.seed, width: drawn.width, height: drawn.height } });
        }
      } else if (imageAnswer) {
        reply = imageAnswer; source = 'picture_answer';
      } else if (resized) {
        reply = resized;
      } else if (describeOnly) {
        reply = seen; source = 'picture';
      } else if (fileTurn?.helper) {
        reply = fileTurn.text; source = fileTurn.source || 'file_analysis';
      } else if (weatherAsk) {
        source = 'weather'; r.aborter = new AbortController();
        update({ content: `Checking ${weatherPhrase(weatherAsk)}…`, source });
        const found = await findWeather(weatherAsk, { locate: browserLocation, signal: r.aborter.signal });
        reply = weatherText(found, storedWeatherUnit());
        update({ content: reply, weather: found.status === 'found' ? found : undefined });
      } else if (online) {
        r.aborter = new AbortController();
        update({ content: online.mode === 'read' ? 'Reading Wikipedia…' : 'Searching the web…', source: online.mode === 'read' ? 'web' : 'web_search' });
        const found = await webAnswer(online, fetch, r.aborter.signal);
        reply = found.text; source = found.engine === 'wikipedia' ? 'web' : 'web_search';
      } else if (tool) {
        [reply, source] = tool;
      } else {


        let painted = performance.now(), held = !drawing && !withFiles;
        for await (const text of model.generate(retained, { maxTokens, temperature })) {
          reply += text;
          held = held && (maybeSearch(reply) || maybePlaces(reply));
          if (performance.now() - painted > 30) { update({ content: held ? 'Thinking…' : reply }); await nextFrame(); painted = performance.now(); }
          if (r.stopped) break;
        }
        const call = held && !r.stopped ? reply.trim().match(SEARCH_CALL) : null;
        const place = held && !r.stopped ? reply.trim().match(PLACES_CALL) : null;
        if (place) {

          reply = ''; source = 'places'; r.aborter = new AbortController();
          update({ content: `Looking for ${placesPhrase(place[1].trim(), place[2].trim())}…`, source });
          const found = await findPlaces(place, { locate: browserLocation, signal: r.aborter.signal });
          reply = placesReply(found);
          update({ content: reply, places: found.status === 'found' ? found : undefined });
          saved = placesSummary(place[1].trim(), place[2].trim());
        } else if (call) {
          reply = ''; source = 'model_web'; r.aborter = new AbortController();
          update({ content: '', source });
          const generate = (messages: Turn[]) => model.generate(messages, { maxTokens: 200, temperature: 0 });

          const fits = (text: string) => model.tokenizer.encode(text).length + 4 + 200 <= model.config.context;
          for await (const piece of searchedAnswer(call[1], prompt, { generate, webAnswer, signal: r.aborter.signal, fits })) {
            reply += piece; update({ content: reply });
            await nextFrame();
            if (r.stopped) break;
          }
        }
      }
      // Tags carry exactly the word asked for: the model only knows the 49 words it saw in training.
      if (shaping && !resized && !r.stopped) reply = withAskedWord(reply, prompt);
      update({ content: reply || '(The model ended its reply without text. Try another wording.)', source, done: true,
        receipt: source === 'picture_answer' ? QUESTION_LIMITS : fileTurn && !fileTurn.helper ? fileTurn.receipt : undefined });
      if (drawing && !(source === 'model' && hasSvg(reply)) && !r.stopped) setError('The model did not produce a complete, supported SVG. Its response is shown above.');
      setInfo(`${source.startsWith('web') ? 'Retrieved online' : source === 'model_web' ? 'Searched the web, then answered on this device' : source === 'places' ? 'Looked up on a map service' : source === 'weather' ? 'Looked up on OpenWeather' : source === 'pixels' ? 'Drawn on this device by Kani Pixels v4' : source === 'document' ? 'Read your PDF on this device' : source === 'picture_answer' ? 'Answered on this device by experimental Aspectus VQA' : source === 'picture' ? 'Described on this device by Kani Aspectus (it can be wrong)' : 'Generated on this device'} in ${((performance.now() - started) / 1000).toFixed(2)}s`
        + (omitted ? ' · Older turns omitted to fit this model' : '') + (r.private ? ' · Attachment chat stays local; not saved to your account.' : shaping ? ' · Check the size before you print.' : source === 'pixels' ? '' : ' · Review and test generated code.'));
      transcript.current.push({ role: 'assistant', content: saved || reply, source, excludeFromContext: withFiles });
      void persist();
      if (!r.stopped) extras.onReply?.(reply, source);
    } catch (failure) {
      setError(message(failure));
      transcript.current.pop();
      update({ done: true, ...(reply ? {} : { content: '(No response generated.)' }) });
    } finally {
      r.aborter = null; r.busy = false; setBusy(false);
    }
    return true;
  }, [persist]);

  const stop = useCallback(() => { refs.current.stopped = true; refs.current.aborter?.abort(); }, []);



  const onChats = useCallback((chats: SavedChat[]) => {
    const r = refs.current;
    setSavedChats(chats);
    const current = chats.find(chat => chat.id === r.chatId);

    if (current && !current.pending && !r.busy && !r.private && JSON.stringify(plain(current.messages || [])) !== JSON.stringify(transcript.current)) {
      transcript.current = plain(current.messages || []); r.saved = true; setItems(toItems(transcript.current));
    }
  }, []);

  const onUser = useCallback((next: User | null) => {
    const r = refs.current, wasSignedIn = Boolean(r.user);
    r.user = next; setUser(next);
    // Web lookups count against the signed-in account's daily allowance (Free 30, Kani Plus 500) instead of the visitor one.
    setLookupToken(next ? () => next.getIdToken() : null);
    r.stopWatchingChats?.(); r.stopWatchingChats = null; setSavedChats([]);
    if (next && r.account) {
      const account = r.account;
      r.stopWatchingChats = account.watchChats(next.uid, onChats, failure => setError('Saved chats are unavailable: ' + account.friendlyError(failure)));
      if (transcript.current.length && !r.saved) void persist();
    } else if (wasSignedIn) {
      startChat();
    }
  }, [onChats, persist, startChat]);

  const deleteChat = useCallback(async (chat: SavedChat) => {
    const r = refs.current;
    if (!r.account || !r.user || !confirm('Delete this chat from your account? This cannot be undone.')) return false;
    try {
      await r.account.deleteChat(r.user.uid, chat.id);
      if (chat.id === r.chatId) startChat();
      return true;
    } catch (failure) { setError('Could not delete the chat: ' + r.account.friendlyError(failure)); return false; }
  }, [startChat]);




  const chosenModel = MODELS.find(m => m.id === modelId)!;
  const base = chosenModel.base, helper = 'helper' in chosenModel ? chosenModel.helper : null;
  useEffect(() => {
    let live = true, gpu: GpuModel | null = null;
    refs.current.model = null; refs.current.helper = null; refs.current.shaper = null; setModel(null); setStatus('loading'); setUpdateAvailable(false); setEngine('');
    const use = (chosen: Model, name: string) => { refs.current.model = chosen; setModel(chosen); setEngine(name); };
    // A public coder fine-tuned by Kelus Corp. (Cide on Qwen2.5-Coder) runs on transformers.js instead of Kani's engine.
    if ('engine' in chosenModel && chosenModel.engine === 'qwen') {
      import('./qwenModel').then(module => module.loadQwenModel(base)).then(loaded => {
        if (!live) { loaded.destroy(); return; }
        gpu = loaded as unknown as GpuModel;
        refs.current.shaping = false; refs.current.coding = true; refs.current.lastAskOnly = false; refs.current.helper = helper;
        use(loaded, loaded.name); setStatus('ready');
      }).catch(failure => { if (live) { setStatus('failed'); setError(message(failure)); } });
      return () => { live = false; gpu?.destroy(); };
    }
    loadModel(base).then(async loaded => {
      if (!live) return;
      // WebGPU where the browser has it; the WebAssembly engine without it, or once the GPU is lost.
      gpu = await gpuModel(loaded).catch(() => null);
      if (!live) { gpu?.destroy(); return; }
      refs.current.shaping = modelId.startsWith('shape');
      refs.current.coding = modelId.startsWith('cide') || refs.current.shaping;
      refs.current.lastAskOnly = /^cide-(2|3|4-1|4-2)$/.test(modelId);
      const onGpu = gpu;
      if (onGpu) void onGpu.lost.then(() => { if (live && refs.current.model === onGpu) use(loaded, ''); });
      refs.current.helper = helper;
      use(onGpu || loaded, onGpu?.name || ''); setStatus('ready');
    }).catch(failure => { if (live) { setStatus('failed'); setError(message(failure)); } });
    return () => { live = false; gpu?.destroy(); };
  }, [base, helper, modelId]);

  const chooseModel = useCallback((id: ModelId) => {
    if (refs.current.busy) return;
    try { localStorage.setItem(MODEL_KEY, id); } catch {  }
    setError(''); setModelId(id);
  }, []);

  useEffect(() => {
    let live = true;
    loadAccount().then(module => {
      if (!live) return;
      refs.current.account = module; setAccount(module); setAccountState('ready');
      module.watchUser(onUser);
    }).catch(() => { if (live) setAccountState('unavailable'); });
    return () => { live = false; };
  }, [onUser]);


  useEffect(() => {
    const check = async () => {
      const current = refs.current.model;
      if (!current) return;
      try {
        const latest = await (await fetch(base + 'b1.json', { cache: 'no-store' })).json();
        if (refs.current.model === current && latest.weights_sha256 !== current.manifest.weights_sha256) setUpdateAvailable(true);
      } catch {  }
    };
    const timer = setInterval(check, 10 * 60 * 1000);
    const visible = () => { if (document.visibilityState === 'visible') void check(); };
    document.addEventListener('visibilitychange', visible);
    return () => { clearInterval(timer); document.removeEventListener('visibilitychange', visible); };
  }, [base]);

  return { modelId, chooseModel, model, engine, status, items, busy, error, setError, info, updateAvailable, account, accountState, user, savedChats, chatId,
    send, stop, startChat, deleteChat, privateChat: () => refs.current.private };
}
