import { BASE, validateProject } from '../../site/training.mjs';
import { Tokenizer } from '../../site/b1.js';
import baseManifest from '../../site/train/base.json';

export interface Example { id: string; question: string; answer: string; split: 'train' | 'validation' }
export interface Project { id: string; name: string; goal: string; recipe: 'quick' | 'practice'; examples: Example[]; updatedAt: number; exportedAt?: number }
export interface CommunityModel { id: string; creator: string; creatorId: string; name: string; description: string;
  manifestUrl: string; manifestSha256: string; weightsSha256: string; baseId: string; steps: number; createdAt: number; official: false }
const pair = (question: string, answer: string, validation = false): Example => ({ id: crypto.randomUUID(), question, answer, split: validation ? 'validation' : 'train' });

export function newProject(template = 'tutor'): Project {
  const examples = template === 'shop' ? [
    pair('What does the example shop sell?', 'Our example shop sells handmade notebooks and greeting cards.'),
    pair('When is the example shop open?', 'The example shop is open Monday to Friday, 10 am to 5 pm.'),
    pair('Where is this example business?', 'This is a fictional practice business, so it has no real street address.'),
    pair('Can I buy a notebook?', 'In this fictional shop example, you can choose a notebook design and ask about available sizes.'),
    pair('What if I want an item you do not sell?', 'I can explain the example shop’s notebook and greeting-card options. I do not have information about other products.'),
    pair('How should your replies sound?', 'Friendly, brief, and clear. I should ask a useful follow-up when information is missing.'),
    pair('Can you guarantee delivery tomorrow?', 'No. This example has no verified delivery policy, so I should not promise a delivery date.'),
    pair('What is the refund policy?', 'A refund policy has not been supplied for this fictional shop. Ask the shop owner for the actual terms.'),
    pair('Do you offer same-day shipping?', 'Shipping details were not provided. I cannot confirm same-day shipping.', true),
    pair('Are these the terms for a real shop?', 'No. These are fictional training examples. Replace them with your business’s accurate information.', true),
  ] : template === 'game' ? [
    pair('Welcome me to the game.', 'Welcome, adventurer! What quest are you working on today?'),
    pair('I keep losing a boss fight.', 'Let’s find the pattern. What attack catches you most often?'),
    pair('How do I get better at aiming?', 'Practice short, controlled movements and adjust sensitivity gradually. What game are you playing?'),
    pair('Should I buy every upgrade?', 'Check what each upgrade changes, then choose one that fits your play style and budget.'),
    pair('I need a break from playing.', 'Good call. Save your progress if you can, stretch, and take the time you need.'),
    pair('My teammate made a mistake.', 'Mistakes happen. Point out the next useful move without insulting them.'),
    pair('Give me a fictional quest.', 'Quest unlocked: rescue a lost library book from the dragon’s reading nook!'),
    pair('Stop the game voice and speak plainly.', 'Of course. I’ll use plain language now.'),
    pair('I am frustrated after another loss.', 'That’s frustrating. A short break can help; then we can look at one part of the match to improve.', true),
    pair('Do you actually play games?', 'I’m an AI, so I don’t personally play. I can discuss games and help reason through strategies.', true),
  ] : [
    pair('Explain a variable simply.', 'A variable is a name for a value. For example, score = 5 gives the name score the value 5.'),
    pair('What is a Python list?', 'A list holds several items in order. For example, colors = ["red", "blue"] contains two colors.'),
    pair('I do not understand loops.', 'A loop repeats a step. Imagine saying hello to each person in a line, one person at a time.'),
    pair('How should I start learning?', 'Pick one small idea, try an example, and explain it in your own words. What would you like to learn?'),
    pair('I made a mistake on an exercise.', 'That’s part of learning. Show me the step where things went wrong and we’ll work through it.'),
    pair('What is HTML?', 'HTML describes the structure of a web page with elements such as headings, paragraphs, and links.'),
    pair('Give me one small practice task.', 'Create a variable called score with the value 10, then print it.'),
    pair('Tell me if you are unsure.', 'If I’m unsure, I should say so and help you check rather than invent an answer.'),
    pair('Explain a function using an everyday example.', 'A function is a reusable set of steps, like a recipe you can follow whenever you want to make the same dish.', true),
    pair('I feel stuck while studying.', 'Let’s make the task smaller. Which part makes sense so far, and where do you get stuck?', true),
  ];
  return { id: crypto.randomUUID(), name: template === 'shop' ? 'My shop helper' : template === 'game' ? 'My game buddy' : 'My patient tutor',
    goal: template === 'shop' ? 'Answer questions about my shop using only the details I provide.' : template === 'game' ? 'A friendly game-guide voice that helps me improve and respects breaks.' : 'Explain coding ideas in simple words, encourage learners, and give small examples.',
    recipe: 'quick', examples, updatedAt: Date.now() };
}

export const emptyExample = (split: Example['split']): Example => pair('', '', split === 'validation');
const tokenizer = new Tokenizer(baseManifest.tokenizer);
export function checkProject(project: Project) {
  const result = validateProject(project);
  for (const [i, example] of project.examples.entries()) {
    if (tokenizer.encode(example.question).length + tokenizer.encode(example.answer).length + 4 > BASE.context) {
      throw new Error(`Example ${i + 1} is too long for this model. Shorten it before training.`);
    }
  }
  return result;
}

export function download(name: string, text: string, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement('a'); link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function encoded(value: unknown) {
  const bytes = new TextEncoder().encode(JSON.stringify(value));
  let text = '';
  for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(text);
}

export async function downloadNotebook(project: Project, creatorUid?: string) {
  checkProject(project);
  const response = await fetch('/train/runtime-bundle.json');
  if (!response.ok) throw new Error('The training notebook could not be prepared. Please retry.');
  const runtime = await response.json();
  if (runtime.format !== 'kani-colab-runtime-v1') throw new Error('Unsupported trainer bundle. Reload this page.');
  const code = `import base64, hashlib, json, pathlib, subprocess, sys, uuid\n` +
    `project = json.loads(base64.b64decode('${encoded({ ...project, creatorUid: creatorUid || null })}'))\n` +
    `bundle = json.loads(base64.b64decode('${encoded(runtime)}'))\n` +
    `root = pathlib.Path('/content') / ('kani-' + project['id'] + '-' + uuid.uuid4().hex[:8])\nroot.mkdir(parents=True, exist_ok=True)\n` +
    `for name, source in bundle['files'].items():\n` +
    `    target = (root / name).resolve()\n` +
    `    if not target.is_relative_to(root.resolve()): raise ValueError('Invalid trainer path')\n` +
    `    if hashlib.sha256(source.encode()).hexdigest() != bundle['sha256'][name]: raise ValueError('Trainer checksum mismatch')\n` +
    `    target.parent.mkdir(parents=True, exist_ok=True)\n    target.write_text(source, encoding='utf-8')\n` +
    `(root / 'project.json').write_text(json.dumps(project), encoding='utf-8')\n` +
    `if (root / 'run/recipe.json').exists():\n    raise RuntimeError('This project already has a run in this runtime. Restart the Colab session for a fresh run.')\n` +
    `subprocess.run([sys.executable, 'studio.py', 'project.json'], cwd=root, check=True)\n` +
    `from google.colab import files\nfiles.download(str(root / 'your-kani.zip'))\n`;
  const notebook = { nbformat: 4, nbformat_minor: 5,
    metadata: { kernelspec: { name: 'python3', display_name: 'Python 3' }, accelerator: 'GPU', colab: { name: 'Train your Kani.ipynb' } },
    cells: [{ cell_type: 'markdown', metadata: {}, source: [
      '# Train your Kani\n\n1. Select **Runtime → Change runtime type → T4 GPU**. Availability depends on Colab.\n',
      '2. Run the cell below. This downloads the Kani base and trains new weights using your examples.\n',
      '3. Download and unzip **your-kani.zip**. Return to Kani → Train → Test & publish.\n\n',
      'This notebook contains your examples. Running it sends them to your Colab runtime. Do not put secrets or private customer data in examples.\n',
      'The publishing ZIP contains weights, a model card, attribution, and training metadata; it does not include the original example text.\n',
      'Training is capped at 30 minutes. You can stop the runtime at any time. A completed run does not guarantee good answers.\n',
    ] }, { cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: code.split(/(?<=\n)/) }] };
  download(`${project.name.replace(/[^a-z0-9-]/gi, '-').slice(0, 50)}.ipynb`, JSON.stringify(notebook, null, 2), 'application/x-ipynb+json');
}

export function importExamples(value: unknown): Example[] {
  if (!Array.isArray(value) || value.length > 500) throw new Error('Import a JSON array or JSONL file with at most 500 examples.');
  return value.map((item, i) => {
    const messages = item?.messages;
    if (messages && (messages.length !== 2 || messages[0]?.role !== 'user' || messages[1]?.role !== 'assistant')) throw new Error(`Row ${i + 1}: use one user question and one assistant answer.`);
    const question = item?.question ?? messages?.[0]?.content, answer = item?.answer ?? messages?.[1]?.content;
    if (typeof question !== 'string' || typeof answer !== 'string') throw new Error(`Row ${i + 1} needs a question and an answer.`);
    if (item.split && !['train', 'validation'].includes(item.split)) throw new Error(`Row ${i + 1}: split must be train or validation.`);
    return pair(question, answer, item.split === 'validation');
  });
}

export async function pinModelLink(value: string) {
  let url: URL;
  try { url = new URL(value); } catch { throw new Error('Paste the link to b1.json from your public Hugging Face repository.'); }
  if (/^\/(?:datasets\/)?[\w.-]+\/[\w.-]+\/?$/.test(url.pathname)) url.pathname = url.pathname.replace(/\/$/, '') + '/resolve/main/b1.json';
  url.pathname = url.pathname.replace('/blob/', '/resolve/');
  if (url.search === '?download=true') url.search = '';
  const match = url.pathname.match(/^\/(datasets\/)?([\w.-]+)\/([\w.-]+)\/resolve\/(main|[a-f0-9]{40})\/b1\.json$/);
  if (url.protocol !== 'https:' || url.hostname !== 'huggingface.co' || url.username || url.password || url.port || url.search || url.hash || !match) throw new Error('Use the public Hugging Face resolve link for b1.json.');
  if (match[4] === 'main') {
    const response = await fetch(`https://huggingface.co/api/${match[1] ? 'datasets' : 'models'}/${match[2]}/${match[3]}`);
    if (!response.ok) throw new Error('That repository is unavailable. Make it public and check its address.');
    const metadata = await response.json();
    if (!/^[a-f0-9]{40}$/.test(metadata.sha)) throw new Error('Could not pin this repository version.');
    url.pathname = url.pathname.replace('/resolve/main/', `/resolve/${metadata.sha}/`);
  }
  return url.href;
}
