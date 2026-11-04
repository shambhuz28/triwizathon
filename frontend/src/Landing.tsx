// First page a visitor sees: what OptimusPrompt is, what it does and how, before they open the analyzer.

const PROBLEMS = [
  { icon: '💸', title: 'Padding costs money', text: 'Greetings, “could you please kindly…”, repeated instructions — every word is a token you pay for, on every call, millions of times a month.' },
  { icon: '🧨', title: 'Blind compression breaks prompts', text: 'Cut words naively and you lose a number, a name, a “never do X” rule or the exact label set — and the model quietly gives a different answer.' },
  { icon: '🤔', title: 'Which version should I send?', text: 'A longer, structured prompt can be more reliable; a shorter one is cheaper. Without measuring, it is guesswork.' },
]

const STEPS = [
  { n: '1', title: 'Understand', color: 'from-sky-500 to-indigo-500', text: 'Cleans the text, finds personal info and planted instructions, splits the prompt into labelled parts and works out the task, its difficulty and its risk.', stages: 'S0 – S3' },
  { n: '2', title: 'Measure & protect', color: 'from-indigo-500 to-violet-500', text: 'Counts tokens and cost, scores how informative every word is with GPT-2 surprisal, then locks everything that must survive: numbers, names, rules, code, label sets.', stages: 'S4 – S5' },
  { n: '3', title: 'Rewrite & recommend', color: 'from-violet-500 to-fuchsia-500', text: 'Builds a detailed Variant A and a short Variant B, checks every lock is still there, and recommends the original, A or B with the trade-offs in numbers.', stages: 'S6 – S10' },
]

const PIPELINE = [
  { id: 'S0', name: 'Retrieve', text: 'Pulls only the relevant passages from attached PDFs, Word, slides or sheets (hybrid FAISS + BM25, reranked).' },
  { id: 'S1', name: 'Clean up', text: 'Fixes broken text, detects language, finds and can redact personal info, flags injected instructions.' },
  { id: 'S2', name: 'Break into parts', text: 'Separates code, JSON and tables; labels each sentence as task, rule, context, example, padding…' },
  { id: 'S3', name: 'Understand the task', text: 'Task type, difficulty, risk level, missing information and a sensible answer-length budget.' },
  { id: 'S4', name: 'Count & profile', text: 'Exact token counts, cost per month, a surprisal heat map and a 0–100 quality score with warnings.' },
  { id: 'S5', name: 'Lock & compress', text: 'Locks critical words, then LLMLingua-2 removes the waste — locks are always kept.' },
  { id: 'S6', name: 'Variant A', text: 'Detailed: role, goal, rules, assumptions, output format and a self-check, built around every lock.' },
  { id: 'S7', name: 'Variant B', text: 'Short: a step-by-step reduction ladder with a lock check after each step; plain text or CSV, whichever is cheaper.' },
  { id: 'S10', name: 'Compare', text: 'Recommends what to send, shows token counts on many real models and can run all versions live on Gemini.' },
]

const SAFETY = [
  { title: 'Locks never get dropped', text: 'Numbers, names, identifiers, restrictions, label sets, code and quotes are verified after every rewrite.' },
  { title: 'High-risk tasks stay intact', text: 'Legal, medical, financial and code prompts only lose padding — the reduction ladder stops early.' },
  { title: 'Personal info detected', text: 'Emails, phone numbers and names are found with Presidio + spaCy and can be swapped for placeholders.' },
  { title: 'Prompt injection flagged', text: 'Instructions hidden inside pasted data or documents are pointed out before they reach a model.' },
]

const TECH = ['FastAPI', 'React + Vite', 'Tailwind CSS', 'spaCy', 'Presidio', 'GPT-2', 'LLMLingua-2', 'MiniLM embeddings', 'FAISS', 'KeyBERT · YAKE', 'tiktoken', 'Gemini API']

export default function Landing({ onStart }: { onStart: () => void }) {
  return (
    <div className="min-h-screen bg-white text-slate-800">
      {/* nav */}
      <header className="sticky top-0 z-20 border-b border-slate-200/70 bg-white/80 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center gap-3 px-4 py-3 sm:px-6">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-600 to-violet-600 text-sm font-bold text-white shadow-sm">OP</div>
          <span className="text-lg font-semibold text-slate-900">OptimusPrompt</span>
          <nav className="ml-auto hidden gap-6 text-sm text-slate-600 md:flex">
            <a href="#what" className="hover:text-indigo-700">What it does</a>
            <a href="#how" className="hover:text-indigo-700">How it works</a>
            <a href="#pipeline" className="hover:text-indigo-700">Pipeline</a>
            <a href="#safety" className="hover:text-indigo-700">Safety</a>
          </nav>
          <button onClick={onStart} className="ml-auto rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 md:ml-6">
            Open analyzer
          </button>
        </div>
      </header>

      {/* hero */}
      <section className="relative overflow-hidden">
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top,_var(--color-indigo-100),_transparent_60%)]" />
        <div className="pointer-events-none absolute -right-32 top-20 h-80 w-80 rounded-full bg-violet-200/40 blur-3xl" />
        <div className="pointer-events-none absolute -left-32 top-40 h-72 w-72 rounded-full bg-sky-200/40 blur-3xl" />
        <div className="relative mx-auto grid max-w-6xl items-center gap-12 px-4 pb-20 pt-16 sm:px-6 lg:grid-cols-2 lg:pt-24">
          <div>
            <span className="inline-flex items-center gap-2 rounded-full border border-indigo-200 bg-white px-3 py-1 text-xs font-medium text-indigo-700 shadow-sm">
              <span className="h-1.5 w-1.5 rounded-full bg-indigo-500" /> Prompt optimisation pipeline · Triwizathon
            </span>
            <h1 className="mt-5 text-4xl font-bold leading-tight tracking-tight text-slate-900 sm:text-5xl">
              Fewer tokens.<br />
              <span className="bg-gradient-to-r from-indigo-600 via-violet-600 to-fuchsia-600 bg-clip-text text-transparent">Same meaning.</span>
            </h1>
            <p className="mt-5 max-w-xl text-lg leading-relaxed text-slate-600">
              OptimusPrompt takes any prompt you would send to an LLM, finds the words that cost money without adding meaning,
              protects the ones that matter, and hands you a <b className="text-slate-800">detailed</b> and a <b className="text-slate-800">short</b> rewrite —
              with a recommendation of which one to send.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <button onClick={onStart} className="rounded-xl bg-indigo-600 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-200 transition hover:-translate-y-0.5 hover:bg-indigo-700">
                Try it on a prompt →
              </button>
              <a href="#how" className="rounded-xl border border-slate-300 bg-white px-6 py-3 text-sm font-semibold text-slate-700 hover:border-slate-400">
                See how it works
              </a>
            </div>
            <dl className="mt-10 grid max-w-md grid-cols-3 gap-4">
              {[['9', 'pipeline stages'], ['2', 'rewritten variants'], ['0', 'locked facts lost']].map(([v, l]) => (
                <div key={l}>
                  <dt className="text-2xl font-bold text-slate-900">{v}</dt>
                  <dd className="text-xs text-slate-500">{l}</dd>
                </div>
              ))}
            </dl>
          </div>

          {/* illustration */}
          <div className="relative">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xl shadow-slate-200/70">
              <div className="mb-3 flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wide text-slate-400">Your prompt</span>
                <span className="text-[10px] text-slate-400">illustration</span>
              </div>
              <p className="font-mono text-[13px] leading-7 text-slate-700">
                <span className="rounded bg-rose-100 text-rose-500 line-through decoration-rose-400">hey, hope you're doing good.</span>{' '}
                <span className="rounded bg-rose-100 text-rose-500 line-through decoration-rose-400">so basically</span>{' '}
                can you read each feedback and tell me if its{' '}
                <span className="rounded bg-emerald-100 px-0.5 font-semibold text-emerald-700">positive, negative or neutral</span>.{' '}
                <span className="rounded bg-amber-100 px-0.5 text-amber-800">only use those 3 words</span>,{' '}
                <span className="rounded bg-rose-100 text-rose-500 line-through decoration-rose-400">dont write stuff like mixed or whatever lol</span>
              </p>
              <div className="mt-4 flex flex-wrap gap-2 text-[11px]">
                <span className="rounded-full bg-rose-50 px-2 py-0.5 text-rose-600">padding · removed</span>
                <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-emerald-700">label set · locked</span>
                <span className="rounded-full bg-amber-50 px-2 py-0.5 text-amber-700">rule · locked</span>
              </div>
            </div>
            <div className="mx-auto h-8 w-px bg-gradient-to-b from-slate-300 to-indigo-400" />
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-2xl border border-indigo-200 bg-indigo-50/60 p-4">
                <div className="text-xs font-bold text-indigo-700">VARIANT A · detailed</div>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">Role, goal, rules, output format and a self-check — for when reliability matters most.</p>
              </div>
              <div className="rounded-2xl border border-violet-200 bg-violet-50/60 p-4">
                <div className="text-xs font-bold text-violet-700">VARIANT B · short</div>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">Only what the model needs, every lock kept — for high-volume, low-cost calls.</p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* what */}
      <section id="what" className="scroll-mt-16 border-t border-slate-100 bg-slate-50 py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <SectionHead kicker="The problem" title="Prompts are written for humans, but billed per token" sub="Most real-world prompts carry politeness, filler and repetition. Removing it saves money — but only if nothing important goes with it." />
          <div className="mt-12 grid gap-5 md:grid-cols-3">
            {PROBLEMS.map(p => (
              <div key={p.title} className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="text-3xl">{p.icon}</div>
                <h3 className="mt-4 font-semibold text-slate-900">{p.title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-600">{p.text}</p>
              </div>
            ))}
          </div>
          <div className="mt-8 rounded-2xl border border-indigo-200 bg-gradient-to-r from-indigo-50 to-violet-50 p-6 text-center">
            <p className="text-slate-700"><b className="text-indigo-700">OptimusPrompt’s answer:</b> analyse the prompt like a linguist, measure it like an accountant, and rewrite it like an editor who is not allowed to change any fact.</p>
          </div>
        </div>
      </section>

      {/* how */}
      <section id="how" className="scroll-mt-16 py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <SectionHead kicker="How it works" title="Three steps, all on local models" sub="The analysis runs on small open models on the server. A real LLM is only called when you press “live run”." />
          <div className="mt-12 grid gap-6 md:grid-cols-3">
            {STEPS.map(s => (
              <div key={s.n} className="relative rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className={`flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br ${s.color} text-lg font-bold text-white shadow`}>{s.n}</div>
                <div className="mt-4 flex items-baseline justify-between">
                  <h3 className="text-lg font-semibold text-slate-900">{s.title}</h3>
                  <span className="font-mono text-xs text-slate-400">{s.stages}</span>
                </div>
                <p className="mt-2 text-sm leading-relaxed text-slate-600">{s.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* pipeline */}
      <section id="pipeline" className="scroll-mt-16 border-t border-slate-100 bg-slate-50 py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <SectionHead kicker="The pipeline" title="Nine stages, each building on the last" sub="Every stage reads what the earlier ones found, and every result is shown in the analyzer so you can see exactly why a word was kept or removed." />
          <ol className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {PIPELINE.map((p, i) => (
              <li key={p.id} className="group relative rounded-2xl border border-slate-200 bg-white p-5 shadow-sm transition hover:-translate-y-0.5 hover:border-indigo-300 hover:shadow-md">
                <div className="flex items-center gap-3">
                  <span className="rounded-lg bg-indigo-50 px-2 py-1 font-mono text-xs font-bold text-indigo-700 group-hover:bg-indigo-600 group-hover:text-white">{p.id}</span>
                  <h3 className="font-semibold text-slate-900">{p.name}</h3>
                  <span className="ml-auto text-xs text-slate-300">{i + 1}/{PIPELINE.length}</span>
                </div>
                <p className="mt-3 text-sm leading-relaxed text-slate-600">{p.text}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* safety */}
      <section id="safety" className="scroll-mt-16 py-20">
        <div className="mx-auto grid max-w-6xl gap-12 px-4 sm:px-6 lg:grid-cols-5">
          <div className="lg:col-span-2">
            <SectionHead align="left" kicker="Built to be trusted" title="Smaller, never wrong-er" sub="Saving tokens is worthless if the answer changes. These guardrails run on every prompt." />
          </div>
          <div className="grid gap-4 sm:grid-cols-2 lg:col-span-3">
            {SAFETY.map(s => (
              <div key={s.title} className="rounded-2xl border border-slate-200 p-5">
                <div className="flex items-center gap-2">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-emerald-100 text-xs text-emerald-700">✓</span>
                  <h3 className="font-semibold text-slate-900">{s.title}</h3>
                </div>
                <p className="mt-2 text-sm leading-relaxed text-slate-600">{s.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* tech */}
      <section className="border-t border-slate-100 bg-slate-50 py-16">
        <div className="mx-auto max-w-6xl px-4 text-center sm:px-6">
          <p className="text-xs font-semibold uppercase tracking-widest text-slate-400">Built with</p>
          <div className="mt-5 flex flex-wrap justify-center gap-2">
            {TECH.map(t => <span key={t} className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-sm text-slate-600">{t}</span>)}
          </div>
        </div>
      </section>

      {/* cta */}
      <section className="py-20">
        <div className="mx-auto max-w-4xl px-4 sm:px-6">
          <div className="rounded-3xl bg-gradient-to-br from-indigo-600 via-violet-600 to-fuchsia-600 p-10 text-center text-white shadow-xl shadow-indigo-200">
            <h2 className="text-3xl font-bold">See it on your own prompt</h2>
            <p className="mx-auto mt-3 max-w-xl text-indigo-100">Paste a prompt or pick a sample, attach documents if you like, and watch all nine stages work through it.</p>
            <button onClick={onStart} className="mt-7 rounded-xl bg-white px-7 py-3 text-sm font-semibold text-indigo-700 shadow transition hover:-translate-y-0.5">
              Open the analyzer →
            </button>
          </div>
        </div>
      </section>

      <footer className="border-t border-slate-200 py-8 text-center text-xs text-slate-400">
        OptimusPrompt · built for Triwizathon
      </footer>
    </div>
  )
}

function SectionHead({ kicker, title, sub, align = 'center' }: { kicker: string; title: string; sub: string; align?: 'center' | 'left' }) {
  return (
    <div className={align === 'center' ? 'mx-auto max-w-2xl text-center' : ''}>
      <p className="text-xs font-semibold uppercase tracking-widest text-indigo-600">{kicker}</p>
      <h2 className="mt-3 text-3xl font-bold tracking-tight text-slate-900">{title}</h2>
      <p className="mt-3 leading-relaxed text-slate-600">{sub}</p>
    </div>
  )
}
