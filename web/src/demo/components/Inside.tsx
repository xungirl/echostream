/**
 * "Under the hood": what sits behind the demo. An animated architecture diagram (read path, write
 * path, release path; dots flow along the edges, one box glows at a time, hover or focus a box for
 * details), measured stress results, and the build journey as a scroll-filled timeline.
 * Content and numbers: ./inside.data.ts.
 */
import { useEffect, useRef, useState, type RefObject } from "react";
import { CountUp, reducedMotion } from "./anim";
import { JOURNEY, NODES, NODE_H, NODE_W, STATS, TOUR, byId, type ArchNode, type Lane } from "./inside.data";

const VB_W = 1200;
const VB_H = 500;
const COLOR: Record<Lane | "echo" | "tab", string> = {
  read: "#4597FF",
  write: "#FF5C7A",
  release: "#7B61FF",
  echo: "#FF5C7A",
  tab: "#00C2FF",
};
const REPORT = "https://xungirl.com/echostream/";
const REPO = "https://github.com/xungirl/echostream";

function useInView<T extends Element>(ref: RefObject<T>, margin = "0px 0px -15% 0px") {
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (typeof IntersectionObserver !== "function") {
      setSeen(true);
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setSeen(true);
          io.disconnect();
        }
      },
      { rootMargin: margin },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [ref, margin]);
  return seen;
}

/** Greedy wrap into at most two lines of about `max` characters. */
function wrap(text: string, max = 23): string[] {
  const words = text.split(" ");
  const lines: string[] = [""];
  for (const w of words) {
    const cur = lines[lines.length - 1];
    if (!cur) lines[lines.length - 1] = w;
    else if ((cur + " " + w).length <= max || lines.length === 2) lines[lines.length - 1] = cur + " " + w;
    else lines.push(w);
  }
  return lines;
}

// ---- edges (orthogonal paths in viewBox units)
const mid = (n: ArchNode) => n.y + NODE_H / 2;
const cx = (n: ArchNode) => n.x + NODE_W / 2;
const OUT = { x: byId.mmr.x, y: 206, w: NODE_W, h: 34 };

interface Edge {
  id: string;
  d: string;
  kind: Lane | "echo";
  label?: { x: number; y: number; text: string };
}
const chain = (ids: string[], kind: Lane): Edge[] =>
  ids.slice(1).map((id, i) => {
    const a = byId[ids[i]];
    const b = byId[id];
    return { id: `${a.id}-${b.id}`, kind, d: `M${a.x + NODE_W} ${mid(a)} H${b.x}` };
  });
const EDGES: Edge[] = [
  ...chain(["api", "ann", "merge", "feat", "rank", "mmr"], "read"),
  { id: "mmr-out", kind: "read", d: `M${cx(byId.mmr)} ${byId.mmr.y + NODE_H} V${OUT.y}` },
  ...chain(["swipe", "streams", "worker", "lua"], "write"),
  {
    id: "lua-feat", kind: "echo", d: `M${cx(byId.lua)} ${byId.lua.y} V${byId.feat.y + NODE_H}`,
    label: { x: cx(byId.lua) + 12, y: 236, text: "the echo: next screen" },
  },
  ...chain(["gate", "canary"], "release"),
  {
    id: "canary-rank", kind: "release",
    d: `M${cx(byId.canary)} ${byId.canary.y} V284 H${cx(byId.rank)} V${byId.rank.y + NODE_H}`,
    label: { x: cx(byId.rank) + 12, y: 236, text: "new model" },
  },
];

function Architecture() {
  const box = useRef<HTMLDivElement>(null);
  const inView = useInView(box);
  const [tour, setTour] = useState(0);
  const [hover, setHover] = useState<string | null>(null);
  const motion = !reducedMotion();

  useEffect(() => {
    if (!inView || !motion || hover) return;
    const t = window.setInterval(() => setTour((k) => (k + 1) % TOUR.length), 1000);
    return () => window.clearInterval(t);
  }, [inView, motion, hover]);

  const active = hover ?? (motion && inView ? TOUR[tour] : null);
  const tip = hover ? byId[hover] : null;

  const nodeProps = (n: ArchNode) => ({
    onMouseEnter: () => setHover(n.id),
    onMouseLeave: () => setHover(null),
    onFocus: () => setHover(n.id),
    onBlur: () => setHover(null),
    onClick: () => setHover((h) => (h === n.id ? null : n.id)),
  });

  return (
    <div className="arch" ref={box}>
      <div className="arch-scroll">
        <div className="arch-inner">
          <svg viewBox={`0 0 ${VB_W} ${VB_H}`} role="img" aria-labelledby="arch-t arch-d">
            <title id="arch-t">echostream architecture</title>
            <desc id="arch-d">
              Read path: API, two-tower vector search over 4 shards, merge of 5 recall paths, real-time features, LightGBM ranking, MMR re-ranking, 10
              videos. Write path: swipe event, Redis Streams partitioned by user, Go workers, an atomic Lua apply into the feature store, which changes
              the next screen. Release path: evaluation gate, then shadow and canary rollout of a new model.
            </desc>
            <defs>
              <pattern id="arch-dots" width="18" height="18" patternUnits="userSpaceOnUse">
                <circle cx="1.5" cy="1.5" r="1.1" className="arch-dot" />
              </pattern>
              {(["read", "write", "release", "echo"] as const).map((k) => (
                <marker key={k} id={`arrow-${k}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M0 0 L10 5 L0 10 z" fill={COLOR[k]} />
                </marker>
              ))}
              <filter id="arch-glow" x="-30%" y="-30%" width="160%" height="160%">
                <feGaussianBlur stdDeviation="7" result="b" />
                <feMerge>
                  <feMergeNode in="b" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>
            <rect width={VB_W} height={VB_H} fill="url(#arch-dots)" />

            {[
              { x: 16, y: 24, w: 1168, h: 236, c: COLOR.read, t: "ZONE 1 · READ PATH · GET /recommend · 250 ms budget" },
              { x: 16, y: 302, w: 760, h: 180, c: COLOR.write, t: "ZONE 2 · WRITE PATH · POST /events" },
              { x: 800, y: 302, w: 384, h: 180, c: COLOR.release, t: "ZONE 3 · RELEASE" },
            ].map((z) => (
              <g key={z.t}>
                <rect x={z.x} y={z.y} width={z.w} height={z.h} rx="16" className="zone" style={{ stroke: z.c }} />
                <rect x={z.x + 18} y={z.y - 11} width={z.t.length * 7.55 + 22} height="22" rx="11" fill={z.c} />
                <text x={z.x + 29} y={z.y + 4} className="zone-t">
                  {z.t}
                </text>
              </g>
            ))}

            {EDGES.map((e) => (
              <g key={e.id}>
                <path d={e.d} className="edge" stroke={COLOR[e.kind]} markerEnd={`url(#arrow-${e.kind})`} />
                {motion &&
                  [0, 1].map((k) => (
                    <circle key={k} r="4" fill={COLOR[e.kind]} className="flow-dot">
                      <animateMotion dur={e.kind === "release" ? "3.2s" : "1.8s"} begin={`${-k * 0.9}s`} repeatCount="indefinite" path={e.d} />
                    </circle>
                  ))}
                {e.label && (
                  <g>
                    <rect x={e.label.x - 6} y={e.label.y - 14} width={e.label.text.length * 6.6 + 14} height="20" rx="10" className="edge-pill" style={{ stroke: COLOR[e.kind] }} />
                    <text x={e.label.x + 1} y={e.label.y} className="edge-t" fill={COLOR[e.kind]}>
                      {e.label.text}
                    </text>
                  </g>
                )}
              </g>
            ))}

            <g className={active === "out" ? "out on" : "out"}>
              <rect x={OUT.x} y={OUT.y} width={OUT.w} height={OUT.h} rx="17" />
              <text x={OUT.x + OUT.w / 2} y={OUT.y + 22} textAnchor="middle">
                10 videos → your screen
              </text>
            </g>

            {NODES.map((n) => {
              const c = COLOR[n.lane];
              const desc = wrap(n.desc);
              return (
                <g
                  key={n.id}
                  className={active === n.id ? "node on" : "node"}
                  transform={`translate(${n.x} ${n.y})`}
                  tabIndex={0}
                  role="button"
                  aria-label={`${n.title}: ${n.tip}`}
                  {...nodeProps(n)}
                >
                  <rect className="node-glow" width={NODE_W} height={NODE_H} rx="12" fill={c} filter="url(#arch-glow)" />
                  <rect className="node-box" width={NODE_W} height={NODE_H} rx="12" style={{ stroke: active === n.id ? c : undefined }} />
                  <rect x="12" y="0" width={NODE_W - 24} height="4" rx="2" fill={c} />
                  <text x="12" y="29" className="n-title">
                    {n.title}
                  </text>
                  <text x="12" y="50" className="n-code" fill={c}>
                    {n.code}
                  </text>
                  {desc.map((line, i) => (
                    <text key={i} x="12" y={71 + i * 16} className="n-desc">
                      {line}
                    </text>
                  ))}
                  {n.inTab && (
                    <g transform={`translate(${NODE_W - 80} -10)`}>
                      <rect width="72" height="19" rx="9.5" fill={COLOR.tab} />
                      <text x="36" y="13.5" textAnchor="middle" className="tab-t">
                        in your tab
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </svg>

          {tip && (
            <div
              className="arch-tip"
              role="tooltip"
              style={{
                left: tip.x > 700 ? undefined : `${(tip.x / VB_W) * 100}%`,
                right: tip.x > 700 ? `${((VB_W - tip.x - NODE_W) / VB_W) * 100}%` : undefined,
                top: tip.lane === "read" ? `${((tip.y + NODE_H + 10) / VB_H) * 100}%` : undefined,
                bottom: tip.lane === "read" ? undefined : `${((VB_H - tip.y + 10) / VB_H) * 100}%`,
                borderTopColor: COLOR[tip.lane],
              }}
            >
              <b>{tip.title}</b>
              <code style={{ color: COLOR[tip.lane] }}>{tip.code}</code>
              <p>{tip.tip}</p>
            </div>
          )}
        </div>
      </div>
      <ul className="arch-legend">
        <li>
          <i style={{ background: COLOR.read }} /> read path: one request
        </li>
        <li>
          <i style={{ background: COLOR.write }} /> write path: one swipe
        </li>
        <li>
          <i style={{ background: COLOR.release }} /> release path: one new model
        </li>
        <li>
          <span className="tab-pill">in your tab</span> re-implemented in TypeScript and running on this page (without the sharding)
        </li>
        <li className="muted">Hover or tap a box for details.</li>
        <li className="muted only-narrow">← Scroll the diagram sideways →</li>
      </ul>
    </div>
  );
}

function Stats() {
  const ref = useRef<HTMLDivElement>(null);
  const seen = useInView(ref);
  return (
    <div className="in-stats" ref={ref}>
      {STATS.map((s) => (
        <div className="in-stat" key={s.label}>
          <b>
            <CountUp value={seen ? s.value : 0} ms={1100} format={s.format} />
          </b>
          <span>{s.label}</span>
          <small>{s.sub}</small>
        </div>
      ))}
    </div>
  );
}

function Bar({ label, value, max, text, color, seen }: { label: string; value: number; max: number; text: string; color: string; seen: boolean }) {
  return (
    <div className="vs-row">
      <span>{label}</span>
      <div className="vs-track">
        <i style={{ width: seen ? `${(100 * value) / max}%` : "0%", background: color }} />
      </div>
      <b>{text}</b>
    </div>
  );
}

function Stress() {
  const ref = useRef<HTMLDivElement>(null);
  const seen = useInView(ref);
  return (
    <div className="stress" ref={ref}>
      <article className="panel s-card">
        <h4>
          <span className="big">100%</span> available across 15 fault-injection runs
        </h4>
        <ul className="faults">
          {["kill a shard primary", "slow a shard +500 ms", "kill a worker", "freeze a feature node", "kill an API replica"].map((f) => (
            <li key={f}>{f}</li>
          ))}
        </ul>
        <p className="muted small">Each fault three times, under load. Degraded answers are labeled; none failed.</p>
      </article>
      <article className="panel s-card">
        <h4>
          <span className="big">12,530,806</span> real events replayed in order
        </h4>
        <p className="zeros">
          <span>
            <b>0</b> duplicates
          </span>
          <span>
            <b>0</b> dead letters
          </span>
          <span>
            <b>0</b> of 7,176 users with a wrong counter
          </span>
        </p>
        <p className="muted small">The full KuaiRec log through nginx → API → streams → workers → feature store.</p>
      </article>
      <article className="panel s-card">
        <h4>
          Python → <span className="go">Go</span> event worker, same algorithm
        </h4>
        <p className="vs-h">events / second, end to end</p>
        <Bar label="Python" value={42276} max={85306} text="42,276" color="#a3abc6" seen={seen} />
        <Bar label="Go" value={85306} max={85306} text="85,306" color="linear-gradient(90deg,#00C2FF,#7B61FF)" seen={seen} />
        <p className="vs-h">CPU seconds per 1M events (lower is better)</p>
        <Bar label="Python" value={74.3} max={74.3} text="74.3 s" color="#a3abc6" seen={seen} />
        <Bar label="Go" value={12.6} max={74.3} text="12.6 s" color="linear-gradient(90deg,#00C2FF,#7B61FF)" seen={seen} />
      </article>
      <article className="panel s-card">
        <h4>
          <span className="big">26.3 ms</span> p99 at 200 requests / second
        </h4>
        <p className="muted small">p50 12.1 ms, 0 errors, through all five recall paths, ranking and re-ranking. Measured on one laptop running every node.</p>
        <p className="honest small">
          Honest scope: all nodes run on one machine (localhost). Fault tolerance, tail latency and event reliability are measured for real;
          scaling across machines is not claimed.
        </p>
      </article>
    </div>
  );
}

function Journey() {
  const list = useRef<HTMLOListElement>(null);
  const [fill, setFill] = useState(0);

  useEffect(() => {
    const el = list.current;
    if (!el) return;
    const update = () => {
      const dots = el.querySelectorAll<HTMLElement>(".rm-item:not(.todo) .rm-dot");
      const last = dots[dots.length - 1];
      if (!last) return;
      const box = el.getBoundingClientRect();
      const d = last.getBoundingClientRect();
      const stop = d.top + d.height / 2 - box.top; // center of the last finished stage, from the top of the list
      if (reducedMotion()) {
        setFill(stop);
        return;
      }
      const reached = window.innerHeight * 0.65 - box.top;
      setFill(Math.max(0, Math.min(stop, reached)));
    };
    update();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    return () => {
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, []);

  return (
    <ol className="rm" ref={list}>
      <span className="rm-rail" aria-hidden="true" />
      <span className="rm-fill" aria-hidden="true" style={{ height: fill }} />
      {JOURNEY.map((s) => (
        <li key={s.n} className={`rm-item ${s.status}`}>
          <span className="rm-dot" aria-hidden="true">
            {s.status !== "todo" && "✓"}
          </span>
          <div className="rm-card">
            <span className="rm-label">
              {s.n}
              {s.status === "current" && <em>latest</em>}
              {s.status === "todo" && <em className="later">planned</em>}
            </span>
            <h4>{s.title}</h4>
            <p>{s.built}</p>
            {s.broke && (
              <p className="rm-broke">
                <b>The hard part:</b> {s.broke}
              </p>
            )}
          </div>
        </li>
      ))}
    </ol>
  );
}

export default function Inside() {
  return (
    <section className="inside" aria-labelledby="inside-h" data-testid="inside">
      <p className="eyebrow">Under the hood</p>
      <h2 id="inside-h" className="inside-h">
        No recommendation API behind this page.
        <br />
        <span className="grad-text">The models were trained here, and the system around them was built from scratch.</span>
      </h2>
      <p className="inside-lead">
        What you just used is the read path of a distributed short-video recommender, re-written in TypeScript so it can run in your tab, and checked
        against the Python original screen by screen (300 of 300 identical). Behind it sits a multi-node backend that this page doesn’t need but the
        project does: sharded vector search, a partitioned event stream, a Go worker, and a release pipeline that can roll a bad model back on its
        own.
      </p>

      <Stats />

      <h3 className="inside-sub">One request, one swipe, one new model</h3>
      <Architecture />

      <h3 className="inside-sub">Broken on purpose</h3>
      <p className="inside-note">A feed backend is only interesting when something fails. So the tests kill, freeze and slow its parts while it serves traffic.</p>
      <Stress />

      <h3 className="inside-sub">13 stages, and what was hard in each</h3>
      <p className="inside-note">Every stage was measured before the next one started. The results that went against the plan are kept, not tuned away.</p>
      <Journey />

      <div className="inside-cta">
        <p>Every number on this page is copied from a file in the repo’s results/ folder, with the command that produced it.</p>
        <div>
          <a className="cta primary-link" href={REPORT}>
            Read the full report
          </a>
          <a className="cta" href={REPO}>
            Code on GitHub
          </a>
          <a className="cta" href="#top">
            ↑ Back to the demo
          </a>
        </div>
      </div>
    </section>
  );
}
