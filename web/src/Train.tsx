import { useEffect, useRef, useState, type FormEvent } from 'react';
import { AccountDialog } from './Account';
import { Icon, KaniMark } from './Brand';
import { ThemeMenu } from './theme';
import { TrainingPlayground } from './TrainingPlayground';
import { loadAccount, loadModel, type Account, type User, type Model } from './engine';
import { BASE, COMMUNITY_API, validateManifest, modelURL, sha256 } from '../../site/training.mjs';
import { checkProject, download, downloadNotebook, emptyExample, importExamples, newProject, pinModelLink, type Project, type CommunityModel } from './training';
import './train.css';

const KEY = 'kani-training-projects-v1', STEPS = ['Your idea', 'Teach it', 'Train', 'Test & publish'];
function savedProjects(): Project[] {
  try {
    const value = JSON.parse(localStorage.getItem(KEY) || '[]');
    if (Array.isArray(value)) {
      const valid = value.filter(p => p && typeof p.id === 'string' && typeof p.name === 'string' && typeof p.goal === 'string' && Array.isArray(p.examples) && p.examples.length <= 500 && p.examples.every((e: any) => e && typeof e.id === 'string' && typeof e.question === 'string' && typeof e.answer === 'string' && ['train', 'validation'].includes(e.split)));
      if (valid.length) return valid;
    }
  } catch { /* Keep a damaged draft from breaking the page. */ }
  return [newProject()];
}
async function api(path = '', init?: RequestInit) {
  let response: Response;
  try { response = await fetch(`${COMMUNITY_API}/v1/models${path}`, init); }
  catch { throw new Error('Community publishing is unavailable. You can still save, train, and test locally. Please retry later.'); }
  const body = await response.json().catch(() => ({ error: 'The community service is unavailable. Try again later.' }));
  if (!response.ok) throw new Error(body.error || 'Community request failed.');
  return body;
}

export default function Train() {
  const [projects, setProjects] = useState<Project[]>(savedProjects), [active, setActive] = useState(projects[0].id);
  const project = projects.find(p => p.id === active) || projects[0];
  const [tab, setTab] = useState(location.hash.startsWith('#community') || location.hash.startsWith('#model/') ? 'community' : 'create');
  const [step, setStep] = useState(0), [error, setError] = useState(''), [storageError, setStorageError] = useState(''), [notice, setNotice] = useState(''), [working, setWorking] = useState(false);
  const [account, setAccount] = useState<Account | null>(null), [user, setUser] = useState<User | null>(null), [signIn, setSignIn] = useState(false);
  const [models, setModels] = useState<CommunityModel[]>([]), [communityState, setCommunityState] = useState('loading'), [reload, setReload] = useState(0), [selected, setSelected] = useState<CommunityModel | null>(null);
  const [files, setFiles] = useState<File[]>([]), [artifact, setArtifact] = useState<Record<string, any> | null>(null), [tested, setTested] = useState(false);
  const [creator, setCreator] = useState(''), [link, setLink] = useState(''), [description, setDescription] = useState(''), [agree, setAgree] = useState(false);
  const [play, setPlay] = useState<Model | null>(null), [playKey, setPlayKey] = useState(0);
  const upload = useRef<HTMLInputElement>(null), artifactInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    document.title = 'Train your Kani · Kani by Kelus';
    let live = true, stop: (() => void) | undefined;
    loadAccount().then(loaded => { if (live) { setAccount(loaded); stop = loaded.watchUser(setUser); } }).catch(() => {});
    return () => { live = false; stop?.(); };
  }, []);
  useEffect(() => {
    try { localStorage.setItem(KEY, JSON.stringify(projects)); setStorageError(''); }
    catch { setStorageError('Your browser could not save this draft. Download a backup before leaving.'); }
  }, [projects]);
  useEffect(() => {
    const changed = () => setTab(location.hash.startsWith('#community') || location.hash.startsWith('#model/') ? 'community' : location.hash === '#projects' ? 'projects' : 'create');
    window.addEventListener('hashchange', changed); return () => window.removeEventListener('hashchange', changed);
  }, []);
  useEffect(() => {
    if (tab !== 'community') return;
    let live = true; setCommunityState('loading');
    api().then(async body => {
      if (!live) return;
      setModels(body.models); setCommunityState('ready');
      const id = location.hash.match(/^#model\/([a-f0-9-]{36})$/)?.[1];
      if (id) {
        const found = body.models.find((model: CommunityModel) => model.id === id) || await api(`/${id}`);
        if (live) setSelected(found);
      }
    }).catch(failure => { if (live) { setCommunityState('failed'); setError(failure.message); } });
    return () => { live = false; };
  }, [tab, reload]);
  const patch = (value: Partial<Project>) => setProjects(all => all.map(p => p.id === project.id ? { ...p, ...value, updatedAt: Date.now() } : p));
  const updateExample = (id: string, value: Record<string, string>) => patch({ examples: project.examples.map(e => e.id === id ? { ...e, ...value } : e) });
  const navigate = (id: string) => { setTab(id); location.hash = id; setError(''); setSelected(null); setPlay(null); };
  function create(template: string) {
    const next = newProject(template); setProjects(all => [next, ...all]); setActive(next.id); setStep(0); navigate('create');
    setNotice('New project created. Your other projects are still saved.');
  }
  async function action(work: () => Promise<void>) {
    if (working) return;
    setWorking(true); setError(''); setNotice('');
    try { await work(); } catch (failure) { setError((failure as Error).message); } finally { setWorking(false); }
  }
  function next() {
    try {
      if (step === 0 && (project.name.trim().length < 3 || project.goal.trim().length < 10)) throw new Error('Add a name and tell us what you want your Kani to do.');
      if (step === 1) checkProject(project);
      setStep(Math.min(3, step + 1)); setError('');
    } catch (failure) { setError((failure as Error).message); }
  }
  async function readExamples(file: File) {
    if (file.size > 2_000_000) throw new Error('Choose an examples file smaller than 2 MB.');
    const text = await file.text(); let value;
    try { value = file.name.endsWith('.jsonl') ? text.split(/\r?\n/).filter(Boolean).map(line => JSON.parse(line)) : JSON.parse(text); }
    catch { throw new Error('Use JSON or JSONL with question and answer fields.'); }
    const backups = value && !Array.isArray(value) && Array.isArray(value.examples) ? [value] : Array.isArray(value) && value.length && value.every(p => p && Array.isArray(p.examples) && typeof p.name === 'string') ? value : null;
    if (backups) {
      if (backups.length > 50) throw new Error('Import at most 50 projects at once.');
      const imported: Project[] = backups.map(p => ({ id: crypto.randomUUID(), name: String(p.name).slice(0, 60), goal: String(p.goal || '').slice(0, 1000), recipe: p.recipe === 'practice' ? 'practice' : 'quick', examples: importExamples(p.examples), updatedAt: Date.now() }));
      setProjects(all => [...imported, ...all]); setActive(imported[0].id); setStep(0); navigate('create'); setNotice('Project backup restored.');
    } else { patch({ examples: importExamples(value) }); setNotice('Examples imported. Keep at least two independent examples in the Check group.'); }
  }
  async function checkFiles() {
    const json = files.find(f => f.name === 'b1.json'), weights = files.find(f => f.name === 'b1.bin');
    if (!json || !weights) throw new Error('Choose both b1.json and b1.bin from your unzipped training download.');
    if (json.size > 150_000 || weights.size !== BASE.bytes) throw new Error('The files have unexpected sizes. Use the original notebook download.');
    const manifest = validateManifest(JSON.parse(await json.text()));
    const fetcher: typeof fetch = async input => new Response(String(input).endsWith('b1.json') ? JSON.stringify(manifest) : await weights.arrayBuffer());
    setPlay(await loadModel(`/local-training/${manifest.weights_sha256}/`, fetcher)); setPlayKey(n => n + 1); setArtifact(manifest); setTested(false);
    setNotice('Files match their checksum. Try questions below before publishing.');
  }
  async function openCommunity(model: CommunityModel) {
    const url = modelURL(model.manifestUrl), response = await fetch(url);
    if (!response.ok) throw new Error('The publisher’s model files are unavailable.');
    if (Number(response.headers.get('Content-Length')) > 150_000) throw new Error('The model description is too large.');
    const bytes = await response.arrayBuffer();
    if (bytes.byteLength > 150_000 || await sha256(bytes) !== model.manifestSha256) throw new Error('The published model description failed verification.');
    const manifest = validateManifest(JSON.parse(new TextDecoder().decode(bytes)));
    if (manifest.weights_sha256 !== model.weightsSha256) throw new Error('The weights no longer match the community record.');
    const fetcher: typeof fetch = async input => String(input).endsWith('b1.json') ? new Response(bytes) : fetch(input);
    setPlay(await loadModel(url.slice(0, url.lastIndexOf('/') + 1), fetcher)); setPlayKey(n => n + 1); setSelected(model);
    setNotice('Community model loaded. Answers run on this device.');
  }
  async function publish(event: FormEvent) {
    event.preventDefault(); if (!user) { setSignIn(true); return; }
    await action(async () => {
      if (!artifact || !tested || !agree) throw new Error('Load and test your model, then confirm it is ready to share.');
      const pinned = await pinModelLink(link), response = await fetch(pinned);
      if (!response.ok) throw new Error('Could not read hosted b1.json. Make the repository public.');
      const hosted = validateManifest(await response.json());
      if (hosted.weights_sha256 !== artifact.weights_sha256) throw new Error('The hosted weights differ from the model you tested.');
      const model = await api('', { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${await user.getIdToken()}` }, body: JSON.stringify({ creator, description, manifestUrl: pinned }) });
      setSelected(model); setTab('community'); location.hash = `model/${model.id}`; setReload(n => n + 1);
      setNotice('Your community model is published. Copy its share link to invite people to try it.');
    });
  }
  return <div className="training-app">
    <a className="skip-link" href="#training-main">Skip to training</a>
    <aside className="workspace-rail" aria-label="Kani navigation"><a className="rail-brand" href="/" aria-label="Kani home"><KaniMark /></a><nav>
      <a className="rail-button" href="/" title="Chat" aria-label="Chat"><Icon name="chat" /></a><a className="rail-button rail-new" href="/train/" aria-current="page" title="Train" aria-label="Train your Kani"><Icon name="train" /></a></nav></aside>
    <div className="training-shell"><header className="studio-header"><a className="wordmark" href="/">kani<span>.</span><small>by kelus</small></a><div className="header-right"><a className="header-link" href="/">Back to chat <Icon name="diagonal" /></a><ThemeMenu /><button className="header-button" onClick={() => setSignIn(true)}>{user ? 'Account' : 'Sign in'}</button></div></header>
    <input ref={upload} type="file" accept=".json,.jsonl" hidden onChange={e => { const file = e.target.files?.[0]; if (file) void action(() => readExamples(file)); e.target.value = ''; }} /><main id="training-main" className="training-main"><div className="training-kicker"><span className="live-dot" /> KANI TRAINING STUDIO</div>
      <div className="training-title-row"><div><h1>Make Kani yours<span>.</span></h1><p>Your examples. Your model. Your name on it.</p></div><span className="training-base">BUILT ON KANI OTTER 4.12</span></div>
      <nav className="training-tabs" aria-label="Training sections">{[['create', 'Create a model'], ['projects', `My projects (${projects.length})`], ['community', 'Community']].map(([id, label]) => <button key={id} aria-current={tab === id ? 'page' : undefined} onClick={() => navigate(id)}>{label}</button>)}</nav>
      {storageError && <p className="training-alert" role="alert">{storageError} <button className="link" onClick={() => download('kani-project-backup.json', JSON.stringify(projects, null, 2))}>Download backup</button></p>}
      {error && <div className="training-alert" role="alert">{error}<button aria-label="Dismiss error" onClick={() => setError('')}><Icon name="close" /></button></div>}
      {notice && <p className="training-notice" role="status">{notice}</p>}
      {tab === 'create' && <>
        <ol className="training-steps" aria-label="Training steps">{STEPS.map((label, index) => <li key={label} aria-current={step === index ? 'step' : undefined}><button onClick={() => { setStep(index); setError(''); }}><span>{index < step ? <Icon name="check" /> : index + 1}</span>{label}</button></li>)}</ol>
        <div className="training-layout"><section className="training-panel" aria-label={STEPS[step]}>
          {step === 0 && <><span className="training-eyebrow">01 / YOUR IDEA</span><h2>A little more you.</h2><p className="training-copy">Make a tutor, shape a character voice, or teach a helper about your project. Start with a template and change its examples.</p>
            <div className="training-templates">{[['tutor', 'Patient tutor', 'Simple explanations'], ['game', 'Game buddy', 'A friendly guide'], ['shop', 'Shop helper', 'Your own FAQ']].map(([id, label, detail]) => <button key={id} onClick={() => create(id)}><Icon name="train" /><strong>{label}</strong><small>{detail}</small></button>)}</div>
            <label className="training-field">Give your model a name<input maxLength={60} value={project.name} onChange={e => patch({ name: e.target.value })} /></label>
            <label className="training-field">What should it be good at?<textarea rows={3} maxLength={1000} value={project.goal} onChange={e => patch({ goal: e.target.value })} /></label><p className="training-tip">This description goes on your model card. The next step’s examples teach it how to answer.</p></>}
          {step === 1 && <><span className="training-eyebrow">02 / TEACH IT</span><h2>Show it a good answer.</h2><p className="training-copy">Write what someone might ask, then your ideal answer. Edit the starter examples to match your idea.</p>
            <div className="training-actions"><button className="training-secondary" onClick={() => upload.current?.click()}><Icon name="attach" />Import examples</button><button className="text-button" onClick={() => download('kani-example-format.json', JSON.stringify([{ question: 'A question someone might ask', answer: 'Your ideal answer', split: 'train' }, { question: 'A different check question', answer: 'A different expected answer', split: 'validation' }], null, 2))}>Get file format</button></div>

            {(['train', 'validation'] as const).map(split => <div className="training-example-group" key={split}><h3>{split === 'train' ? 'Practice examples' : 'Check examples'} <span>{project.examples.filter(e => e.split === split).length}</span></h3><p>{split === 'train' ? 'It learns from these. Start with at least 8.' : 'At least 2 different examples to measure progress. These stay out of training.'}</p>
              {project.examples.filter(e => e.split === split).map((example, i) => <div className="training-example" key={example.id}><div className="training-example-top"><span>{split === 'train' ? 'PRACTICE' : 'CHECK'} {i + 1}</span><button aria-label={`Remove ${split} example ${i + 1}`} onClick={() => patch({ examples: project.examples.filter(e => e.id !== example.id) })}><Icon name="close" /></button></div>
                <label>Someone asks<textarea rows={2} maxLength={1800} value={example.question} onChange={e => updateExample(example.id, { question: e.target.value })} /></label><label>Your ideal answer<textarea rows={3} maxLength={1800} value={example.answer} onChange={e => updateExample(example.id, { answer: e.target.value })} /></label>
                <label className="training-split">Use for<select value={example.split} onChange={e => updateExample(example.id, { split: e.target.value })}><option value="train">Practice</option><option value="validation">Check</option></select></label></div>)}
              <button className="training-secondary" disabled={project.examples.length >= 500} onClick={() => patch({ examples: [...project.examples, emptyExample(split)] })}><Icon name="plus" />Add {split === 'train' ? 'practice' : 'check'} example</button></div>)}</>}
          {step === 2 && <><span className="training-eyebrow">03 / TRAIN</span><h2>Your examples become new weights.</h2><p className="training-copy">The notebook is set up for you. Training runs on your Colab GPU; the finished Kani runs on your device.</p>
            <fieldset className="training-recipes"><legend>How much practice?</legend>{[['quick', 'Quick try', '100 steps. A first check of your examples.'], ['practice', 'More practice', '300 steps. Check for repetition and forgotten skills afterwards.']].map(([id, title, detail]) => <label key={id}><input type="radio" name="recipe" checked={project.recipe === id} onChange={() => patch({ recipe: id as Project['recipe'] })} /><span><strong>{title}</strong><small>{detail}</small></span></label>)}</fieldset>
            <ol className="training-instructions"><li><strong>Download your notebook</strong><span>It includes your examples and the ready-made trainer.</span></li><li><strong>Open it in Google Colab</strong><span>Use File → Upload notebook. Select Runtime → Change runtime type → T4 GPU.</span></li><li><strong>Run the cell</strong><span>Training is capped at 30 minutes. Download and unzip your-kani.zip when it finishes.</span></li></ol>
            <div className="training-actions"><button className="training-primary" disabled={working} onClick={() => void action(async () => { await downloadNotebook(project, user?.uid); patch({ exportedAt: Date.now() }); setNotice('Notebook downloaded. Open it in Colab, then return with your trained files.'); })}><Icon name="download" />{working ? 'Preparing…' : 'Download training notebook'}</button><a className="training-secondary" href="https://colab.research.google.com/" target="_blank" rel="noreferrer">Open Colab <Icon name="diagonal" /></a></div>
            <p className="training-tip">The notebook contains your examples, which go to Colab when you run it. Keep passwords and private customer details out. <a href="https://research.google.com/colaboratory/faq.html" target="_blank" rel="noreferrer">GPU access depends on availability.</a></p>{project.exportedAt && <p className="training-notice">Notebook prepared {new Date(project.exportedAt).toLocaleString()}. Kani cannot see your Colab run’s status.</p>}</>}
          {step === 3 && <><span className="training-eyebrow">04 / TEST & PUBLISH</span><h2>Meet your Kani.</h2><p className="training-copy">Unzip the notebook’s download. Choose b1.json and b1.bin together. Your files and test chats stay on this device.</p>
            <input ref={artifactInput} type="file" multiple accept=".json,.bin" hidden onChange={e => { setFiles(Array.from(e.target.files || [])); setArtifact(null); setTested(false); setPlay(null); }} />
            <div className="training-upload"><Icon name="attach" /><strong>{files.length ? files.map(f => f.name).join(' + ') : 'Bring back your trained files'}</strong><span>Choose both files from your-kani.zip</span><button className="training-secondary" onClick={() => artifactInput.current?.click()}>Choose model files</button></div>
            <button className="training-primary" disabled={working || !files.length} onClick={() => void action(checkFiles)}>{working ? 'Checking and loading…' : 'Check files & try my model'}</button>{play && artifact && <TrainingPlayground key={playKey} model={play} onReply={() => setTested(true)} />}
            <form className="training-publish" onSubmit={publish}><h3>Let other people try it.</h3><p>Upload the ZIP’s unzipped files to a <a href="https://huggingface.co/new" target="_blank" rel="noreferrer">public Hugging Face model repository</a>. Drag the files into that repository, then paste its address here. We find b1.json and pin the version for you.</p>
              <label className="training-field">Your creator name<input maxLength={40} value={creator} onChange={e => setCreator(e.target.value)} placeholder="Your name or handle" /></label><label className="training-field">What does your model do?<textarea rows={3} maxLength={1000} value={description} onChange={e => setDescription(e.target.value)} placeholder="Its strengths, limits, and things to check." /></label>
              <label className="training-field">Hugging Face repository or b1.json link<input type="url" value={link} onChange={e => setLink(e.target.value)} placeholder="https://huggingface.co/you/your-kani" /></label><label className="training-checkbox"><input type="checkbox" checked={agree} onChange={e => setAgree(e.target.checked)} />I tested this model, have permission to share it, and kept its license and Kani attribution.</label>
              {!tested && <p className="training-tip">Get a real model response in the test chat to enable publishing.</p>}<button className="training-primary" disabled={working || !tested || !agree}>{working ? 'Publishing…' : user ? 'Publish community model' : 'Sign in to publish'}<Icon name="diagonal" /></button></form></>}
          <div className="training-step-actions"><button className="text-button" disabled={step === 0} onClick={() => { setStep(step - 1); setError(''); }}>← Back</button><span>{storageError ? 'Draft not saved' : 'Draft saved on this device'}</span>{step < 3 && <button className="training-secondary" onClick={next}>Continue <Icon name="diagonal" /></button>}</div>
        </section><aside className="training-aside"><div className="training-summary"><span className="training-eyebrow">YOUR MODEL</span><h3>{project.name || 'Untitled Kani'}</h3><p>{project.goal}</p><dl><div><dt>Starting model</dt><dd>{BASE.name}</dd></div><div><dt>Practice / check</dt><dd>{project.examples.filter(e => e.split === 'train').length} / {project.examples.filter(e => e.split === 'validation').length}</dd></div><div><dt>Finished model</dt><dd>Runs on your device</dd></div></dl><button className="text-button" onClick={() => download('kani-project.json', JSON.stringify(project, null, 2))}>Download project backup <Icon name="download" /></button></div>
          <div className="training-credit"><Icon name="check" /><h3>Your work, with a trail.</h3><p>Publishing links the model to your account and keeps its Kani base credit and file fingerprints. Community models are labelled separately from Kelus releases.</p><p>Checksums check file integrity. They do not prove who trained a model or stop copying open-source weights.</p></div></aside></div></>}
      {tab === 'projects' && <section><div className="training-section-head"><div><h2>Your workshop.</h2><p>Drafts stay in this browser. Download a backup to move them.</p><button className="text-button" onClick={() => upload.current?.click()}>Import project backup</button></div><button className="training-primary" onClick={() => create('tutor')}><Icon name="plus" />New project</button></div><div className="training-card-grid">{projects.map(p => <article className="training-model-card" key={p.id}><span className="training-eyebrow">LOCAL DRAFT</span><h3>{p.name || 'Untitled Kani'}</h3><p>{p.goal}</p><small>{p.examples.length} examples · Edited {new Date(p.updatedAt).toLocaleDateString()}</small><button className="training-secondary" onClick={() => { setActive(p.id); navigate('create'); setStep(0); }}>Open project <Icon name="diagonal" /></button></article>)}</div></section>}
      {tab === 'community' && <section><div className="training-section-head"><div><h2>Made with Kani.</h2><p>Published by creators. Not endorsed by Kelus.</p></div><button className="training-secondary" disabled={communityState === 'loading'} onClick={() => setReload(n => n + 1)}>Refresh</button></div>
        {communityState === 'loading' && <p role="status">Loading community models…</p>}{communityState === 'failed' && <button className="training-secondary" onClick={() => setReload(n => n + 1)}>Retry community</button>}
        {communityState === 'ready' && !models.length && <div className="training-empty"><Icon name="train" /><h3>The first chapter is yours.</h3><p>No models have been published yet. Train and test one, then share it here.</p><button className="training-primary" onClick={() => navigate('create')}>Create a model</button></div>}
        {selected && <article className="training-selected"><div className="training-model-heading"><span className="training-eyebrow">COMMUNITY · NOT AN OFFICIAL RELEASE</span><button className="text-button" onClick={() => { setSelected(null); setPlay(null); location.hash = 'community'; }}>Close <Icon name="close" /></button></div><h2>{selected.name}</h2><p>{selected.description}</p><p className="training-byline">By {selected.creator} · Account {selected.creatorId.slice(0, 8)} · {selected.steps} steps</p><p className="training-tip">Based on Otter 4.12 (creator-declared). Integrity is checked when loaded; training process and quality are not verified.</p>
          <div className="training-actions"><button className="training-primary" disabled={working} onClick={() => void action(() => openCommunity(selected))}>{working ? 'Loading model…' : 'Chat with this model'}</button><button className="training-secondary" onClick={() => void action(async () => { await navigator.clipboard.writeText(`${location.origin}/train/#model/${selected.id}`); setNotice('Share link copied.'); })}>Copy share link</button><a className="text-button" href={selected.manifestUrl} target="_blank" rel="noreferrer">Model files <Icon name="diagonal" /></a></div><code className="training-fingerprint">Weights SHA-256: {selected.weightsSha256}</code>{play && <TrainingPlayground key={playKey} model={play} />}
          <div className="training-actions"><button className="text-button" onClick={() => { if (!user) { setSignIn(true); return; } const reason = prompt('Describe the attribution, impersonation, or content issue (at least 10 characters).'); if (reason) void action(async () => { await api(`/${selected.id}/report`, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${await user.getIdToken()}` }, body: JSON.stringify({ reason }) }); setNotice('Report submitted for review.'); }); }}>Report an issue</button>
            {user?.uid === selected.creatorId && <button className="text-button" onClick={() => void action(async () => { await api(`/${selected.id}`, { method: 'DELETE', headers: { Authorization: `Bearer ${await user.getIdToken()}` } }); setSelected(null); setPlay(null); setReload(n => n + 1); setNotice('Model withdrawn from the listing.'); })}>Withdraw my model</button>}</div></article>}
        <div className="training-card-grid">{models.map(model => <article className="training-model-card" key={model.id}><span className="training-eyebrow">COMMUNITY</span><h3>{model.name}</h3><p>{model.description}</p><small>By {model.creator} · {model.steps} steps</small><button className="training-secondary" onClick={() => { setSelected(model); setPlay(null); location.hash = `model/${model.id}`; }}>View & try <Icon name="diagonal" /></button></article>)}</div></section>}
      <footer className="training-footer"><span>Open source. Trained from scratch by Kelus. Made personal by you.</span><a href="https://github.com/KelusIDE/KelusModelB1" target="_blank" rel="noreferrer">Source & license <Icon name="diagonal" /></a></footer>
    </main></div><AccountDialog open={signIn} onClose={() => setSignIn(false)} account={account} user={user} chats={[]} current="" onOpenChat={() => {}} onDeleteChat={async () => false} onNewChat={() => location.assign('/')} />
  </div>;
}
