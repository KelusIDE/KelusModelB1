import { useEffect, useRef, useState, type FormEvent } from 'react';
import { gpuModel, prepareReply, type GpuModel, type Model, type Turn } from './engine';
import { Icon } from './Brand';

export function TrainingPlayground({ model, onReply }: { model: Model; onReply?: () => void }) {
  const [turns, setTurns] = useState<Turn[]>([]), [question, setQuestion] = useState(''), [busy, setBusy] = useState(false), [error, setError] = useState('');
  const state = useRef({ stopped: false, live: true, busy: false, model, gpu: null as GpuModel | null });
  useEffect(() => {
    const s = state.current; s.live = true;
    gpuModel(model).then(gpu => {
      if (!s.live) { gpu?.destroy(); return; }
      s.gpu = gpu; s.model = gpu || model;
      if (gpu) void gpu.lost.then(() => { if (s.live) s.model = model; });
    }).catch(() => {});
    return () => { s.live = false; s.stopped = true; if (!s.busy) s.gpu?.destroy(); };
  }, [model]);
  async function submit(event: FormEvent) {
    event.preventDefault(); const s = state.current;
    if (!question.trim() || s.busy) return;
    s.busy = true; s.stopped = false; setBusy(true); setError('');
    const history = [...turns, { role: 'user' as const, content: question.trim() }];
    setQuestion(''); setTurns([...history, { role: 'assistant', content: '' }]);
    let reply = '';
    try {
      const { retained, tool } = prepareReply(s.model, history, 160);
      if (tool) reply = tool[0];
      else for await (const chunk of s.model.generate(retained, { maxTokens: 160, temperature: 0 })) {
        if (!s.live || s.stopped) break;
        reply += chunk; setTurns([...history, { role: 'assistant', content: reply }]);
        await new Promise(resolve => setTimeout(resolve, 0));
      }
      if (s.live) {
        setTurns([...history, { role: 'assistant', content: reply || 'No response generated. Try a different question.' }]);
        if (reply.trim() && !tool && !s.stopped) onReply?.();
      }
    } catch (failure) { if (s.live) setError((failure as Error).message); }
    finally { s.busy = false; if (s.live) setBusy(false); else s.gpu?.destroy(); }
  }
  return <section className="training-playground" aria-label="Try your model"><h3>{model.manifest.name}</h3><p>On-device test chat · check accuracy, ordinary tasks, and requests to change tone.</p>
    <div className="training-transcript" aria-live="polite">{turns.map((turn, i) => <div className={`training-turn ${turn.role}`} key={i}><small>{turn.role === 'user' ? 'YOU' : model.manifest.name}</small><p>{turn.content || 'Thinking…'}</p></div>)}</div>
    {error && <p role="alert" className="training-alert">{error}</p>}
    <form onSubmit={submit}><label className="sr-only" htmlFor="training-question">Test question</label><textarea id="training-question" rows={2} maxLength={1800} value={question} onChange={event => setQuestion(event.target.value)} placeholder="Ask a question your model should handle…" />
      <div className="training-actions">{busy ? <button type="button" className="training-secondary" onClick={() => { state.current.stopped = true; }}>Stop</button> : <button className="training-primary" disabled={!question.trim()}>Send <Icon name="arrow" /></button>}
        <button className="text-button" type="button" disabled={busy} onClick={() => setTurns([])}>Clear test chat</button></div></form>
  </section>;
}
