// Shared browser/API validation. Community metadata describes declared lineage;
// neither a checksum nor a parent ID proves how somebody trained their weights.
import base from './train/base.json' with { type: 'json' };

export const BASE = Object.freeze({ id: 'otter-4-12', name: base.name, bytes: base.bytes,
  sha256: base.weights_sha256, context: base.config.context, parameters: base.parameters });
export const COMMUNITY_API = 'https://kani-community.chatgpt-ai-5-2o2.workers.dev';
export const ATTRIBUTION = 'Based on Kani Otter 4.12, developed by Kelus. Community derivative; not an official Kelus release.';
export const MAX_EXAMPLES = 500;
const digest = /^[a-f0-9]{64}$/;
const normal = text => text.trim().toLowerCase().replace(/\s+/g, ' ');

export function validateProject(project) {
  if (!project || typeof project !== 'object') throw new Error('Choose a training project.');
  const name = String(project.name || '').trim();
  if (name.length < 3 || name.length > 60) throw new Error('Give your Kani a name between 3 and 60 characters.');
  if (/\b(official|kelus)\b/i.test(name)) throw new Error('Choose your own model name. Official and Kelus names are reserved.');
  if (typeof project.goal !== 'string' || project.goal.trim().length < 10 || project.goal.length > 1000) throw new Error('Describe what you want your model to do (10–1,000 characters).');
  if (!['quick', 'practice'].includes(project.recipe)) throw new Error('Choose a training recipe.');
  if (!Array.isArray(project.examples) || project.examples.length > MAX_EXAMPLES) throw new Error(`Use at most ${MAX_EXAMPLES} examples.`);
  const questions = new Set(), answers = new Map();
  const counts = { train: 0, validation: 0 };
  for (const [i, example] of project.examples.entries()) {
    if (!example || !['train', 'validation'].includes(example.split)) throw new Error(`Example ${i + 1}: choose practice or check.`);
    for (const key of ['question', 'answer']) {
      if (typeof example[key] !== 'string' || !example[key].trim()) throw new Error(`Example ${i + 1}: add both a question and an ideal answer.`);
      if (example[key].length > 1800) throw new Error(`Example ${i + 1}: keep each question and answer under 1,800 characters.`);
    }
    const q = normal(example.question), a = normal(example.answer);
    if (questions.has(q)) throw new Error(`Example ${i + 1}: this question is repeated. Give it a new wording or remove it.`);
    if (answers.has(a) && answers.get(a) !== example.split) throw new Error(`Example ${i + 1}: check answers must differ from practice answers.`);
    questions.add(q); answers.set(a, example.split); counts[example.split]++;
  }
  if (counts.train < 8 || counts.validation < 2) throw new Error('Add at least 8 practice examples and 2 separate check examples.');
  return { name, counts };
}

export function trainingRows(project) {
  validateProject(project);
  return project.examples.map(example => ({ split: example.split, messages: [
    { role: 'user', content: example.question.trim() }, { role: 'assistant', content: example.answer.trim() },
  ] }));
}

export function validateManifest(manifest) {
  if (!manifest || manifest.format !== 'kelus-b1-web' || manifest.version !== 1) throw new Error('This is not a Kani browser model. Choose its b1.json file.');
  if (manifest.bytes !== BASE.bytes || manifest.quantization !== 'int8-per-channel' || !digest.test(manifest.weights_sha256)) throw new Error('The model size, quantization, or checksum is invalid.');
  for (const key of ['context', 'width', 'heads', 'layers', 'vocab_size', 'positions', 'tie_embeddings', 'dropout']) {
    if (manifest.config?.[key] !== base.config[key]) throw new Error('This model does not match the supported Otter 4.12 architecture.');
  }
  if (JSON.stringify(manifest.tokenizer) !== JSON.stringify(base.tokenizer) ||
      JSON.stringify(manifest.tensors) !== JSON.stringify(base.tensors)) throw new Error('The tokenizer or tensor layout does not match this Kani base.');
  if (typeof manifest.name !== 'string' || manifest.name.length < 3 || manifest.name.length > 60 || /\b(official|kelus)\b/i.test(manifest.name)) throw new Error('The community model needs its own name.');
  const origin = manifest.provenance;
  if (origin?.format !== 'kani-training-v1' || origin.base_id !== BASE.id || origin.base_weights_sha256 !== BASE.sha256 ||
      !digest.test(origin.examples_sha256) || !digest.test(origin.recipe_sha256) || !digest.test(origin.trainer_sha256)) throw new Error('The model is missing its Kani training record. Export it from the training notebook.');
  if (!Number.isInteger(manifest.training?.steps) || manifest.training.steps < 1 || !Number.isFinite(manifest.training.validation_loss)) throw new Error('The model has no completed training results.');
  if (manifest.license !== 'Apache-2.0' || manifest.attribution !== ATTRIBUTION) throw new Error('The Kani license and original attribution must be preserved.');
  if (manifest.weights_sha256 === BASE.sha256) throw new Error('These are the unchanged base weights, not a trained variant.');
  return manifest;
}

export function modelURL(value) {
  let url;
  try { url = new URL(value); } catch { throw new Error('Paste the Hugging Face URL for b1.json.'); }
  if (url.protocol !== 'https:' || url.hostname !== 'huggingface.co' || url.port || url.username || url.password || url.search || url.hash ||
      !/^\/(?:datasets\/)?[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*\/resolve\/[a-f0-9]{40}\/b1\.json$/.test(url.pathname)) {
    throw new Error('Use a public Hugging Face b1.json URL pinned to a 40-character commit, not main.');
  }
  return url.href;
}

export const sha256 = async bytes => [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(n => n.toString(16).padStart(2, '0')).join('');
