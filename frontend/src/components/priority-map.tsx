import { useEffect, useMemo, useState, type ComponentType, type SVGProps } from 'react'
import { AudioWaveform, ChartNoAxesColumn, FileText, Network, ScanText, Tags } from 'lucide-react'
import { MODULE_INFO } from '@/moduleInfo'
import { MODULE_ORDER, type EvaluationReport, type PolicyView } from '@/types'
import { formatPercent } from '@/lib/format'
import { cn } from '@/lib/utils'

type Tier = 1 | 2 | 3
type Icon = ComponentType<SVGProps<SVGSVGElement>>

const ICONS: Record<string, Icon> = {
  ocr_injection: ScanText,
  metadata: Tags,
  statistical_stego: ChartNoAxesColumn,
  dct_analysis: AudioWaveform,
  cnn_stego: Network,
  pdf_structure: FileText,
}

const W = 640
const H = 520
const CX = W / 2
const CY = H / 2
const RINGS = [112, 172, 222]

const TIER_LABEL: Record<Tier, string> = {
  1: 'Can force a block on its own',
  2: 'Counted in the blended score',
  3: 'Shown for information, not counted',
}

interface Node {
  id: string
  name: string
  weight: number
  tier: Tier
  rank: number
  x: number
  y: number
  r: number
  detection: number | null
  falsePositive: number | null
  override: number | null
  angle: number
  available: boolean
}

function buildNodes(policy: PolicyView, report: EvaluationReport | undefined): Node[] {
  const status = new Map(policy.detectors.map((d) => [d.name, d]))
  const content = new Set(policy.content_match_detectors)
  const statistical = new Set(policy.statistical_detectors)

  const base = MODULE_ORDER.map((id) => {
    const s = status.get(id)
    const outside = s?.advisory || s?.available === false
    const tier: Tier = outside ? 3 : content.has(id) || statistical.has(id) ? 1 : 2
    const metrics = report?.summary?.per_module?.[id]
    return {
      id,
      name: MODULE_INFO[id].short,
      weight: policy.weights[id] ?? 0,
      tier,
      detection: metrics ? metrics.tpr : null,
      falsePositive: metrics ? metrics.fpr : null,
      override: content.has(id) ? policy.content_match_override : statistical.has(id) ? policy.statistical_override : null,
    }
  }).sort((a, b) => a.tier - b.tier || b.weight - a.weight)

  const tiers = ([1, 2, 3] as const).filter((t) => base.some((n) => n.tier === t))
  const ringFor = (t: Tier) => RINGS[Math.min(tiers.indexOf(t), RINGS.length - 1)]
  const count = base.length
  const seen: Record<number, number> = {}

  return base.map((n, rank) => {
    // Spread nodes evenly around the circle in priority order, starting top right.
    const angle = ((-70 + (rank * 360) / count) * Math.PI) / 180
    const inTier = seen[n.tier] ?? 0
    seen[n.tier] = inTier + 1
    const radius = ringFor(n.tier) - Math.min(inTier, 2) * 0 + (inTier === 0 ? -8 : 0)
    return {
      ...n,
      rank,
      x: CX + radius * Math.cos(angle),
      y: CY + radius * Math.sin(angle),
      r: 15 + n.weight * 42,
      angle,
      available: status.get(n.id)?.available !== false,
    }
  })
}

/** A curved edge from the centre to a node. */
function edgePath(n: Node) {
  const mx = (CX + n.x) / 2
  const my = (CY + n.y) / 2
  const dx = n.x - CX
  const dy = n.y - CY
  // Control point pushed sideways a little so edges read as flows, not spokes.
  const bend = 0.16
  return `M${CX},${CY} Q${mx - dy * bend},${my + dx * bend} ${n.x},${n.y}`
}

export function PriorityMap({ policy, report }: { policy: PolicyView; report?: EvaluationReport }) {
  const nodes = useMemo(() => buildNodes(policy, report), [policy, report])
  const [selected, setSelected] = useState<string | null>(null)
  const [hover, setHover] = useState<string | null>(null)
  const [drawn, setDrawn] = useState(false)
  const [calm, setCalm] = useState(false)

  useEffect(() => {
    setCalm(window.matchMedia('(prefers-reduced-motion: reduce)').matches)
    const frame = requestAnimationFrame(() => setDrawn(true))
    return () => cancelAnimationFrame(frame)
  }, [])

  const activeId = hover ?? selected ?? nodes[0]?.id
  const active = nodes.find((n) => n.id === activeId) ?? nodes[0]
  const maxWeight = Math.max(...nodes.map((n) => n.weight), 0.01)
  const tiersPresent = ([1, 2, 3] as const).filter((t) => nodes.some((n) => n.tier === t))

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
      <div className="space-y-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="group"
          aria-label="Map of the detectors around the decision. Detectors with higher priority sit closer to it; larger circles carry more weight."
          className="mx-auto h-auto w-full max-w-[820px]"
        >
          {tiersPresent.map((tier, i) => (
            <g key={tier}>
              <circle cx={CX} cy={CY} r={RINGS[i]} fill="none" className="stroke-border" strokeDasharray={tier === 3 ? '2 6' : undefined} />
            </g>
          ))}

          {nodes.map((n, i) => {
            const dim = active && active.id !== n.id
            const path = edgePath(n)
            const counted = n.tier !== 3
            return (
              <g key={`e-${n.id}`} className={cn('transition-opacity duration-200', dim && 'opacity-40')}>
                <path
                  d={path}
                  pathLength={1}
                  fill="none"
                  className={counted ? 'stroke-foreground' : 'stroke-muted-foreground/70'}
                  strokeWidth={1 + (n.weight / maxWeight) * 3.5}
                  strokeLinecap="round"
                  strokeDasharray={counted ? 1 : '0.02 0.03'}
                  strokeDashoffset={counted && !drawn && !calm ? 1 : 0}
                  style={{ transition: calm ? 'none' : `stroke-dashoffset 1s cubic-bezier(0.22,1,0.36,1) ${i * 90}ms` }}
                />
                {!calm && counted ? (
                  <circle r={2.6} className="fill-foreground">
                    <animateMotion dur={`${3 + i * 0.35}s`} repeatCount="indefinite" path={path} keyPoints="1;0" keyTimes="0;1" calcMode="linear" />
                  </circle>
                ) : null}
              </g>
            )
          })}

          {/* The decision */}
          <g>
            {!calm ? <circle cx={CX} cy={CY} r={50} fill="none" className="stroke-foreground decision-pulse" strokeWidth={1} /> : null}
            <circle cx={CX} cy={CY} r={46} className="fill-foreground" />
            <text x={CX} y={CY - 3} textAnchor="middle" className="fill-background text-[15px] font-semibold">
              Decision
            </text>
            <text x={CX} y={CY + 15} textAnchor="middle" className="fill-background/70 text-[11px]">
              allow, flag, block
            </text>
          </g>

          {nodes.map((n) => {
            const Glyph = ICONS[n.id]
            const dim = active && active.id !== n.id
            const isActive = active?.id === n.id
            const circumference = 2 * Math.PI * (n.r + 7)
            const cos = Math.cos(n.angle)
            const sin = Math.sin(n.angle)
            const reach = n.r + 24
            const lx = n.x + cos * reach
            const ly = n.y + sin * reach + (sin > 0.3 ? 8 : sin < -0.3 ? -4 : 4)
            const anchor = cos > 0.35 ? 'start' : cos < -0.35 ? 'end' : 'middle'
            return (
              <g
                key={n.id}
                tabIndex={0}
                role="button"
                aria-pressed={selected === n.id}
                aria-label={`${n.name}. ${TIER_LABEL[n.tier]}. Weight ${n.weight.toFixed(2)}.`}
                onMouseEnter={() => setHover(n.id)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => setHover(n.id)}
                onBlur={() => setHover(null)}
                onClick={() => setSelected(n.id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    setSelected(n.id)
                  }
                }}
                className={cn('cursor-pointer outline-none transition-opacity duration-200', dim && 'opacity-50')}
              >
                {n.detection != null ? (
                  <>
                    <circle cx={n.x} cy={n.y} r={n.r + 7} fill="none" className="stroke-border" strokeWidth={3} />
                    <circle
                      cx={n.x}
                      cy={n.y}
                      r={n.r + 7}
                      fill="none"
                      className="stroke-foreground"
                      strokeWidth={3}
                      strokeLinecap="round"
                      strokeDasharray={`${circumference * n.detection} ${circumference}`}
                      transform={`rotate(-90 ${n.x} ${n.y})`}
                    />
                  </>
                ) : (
                  <circle cx={n.x} cy={n.y} r={n.r + 7} fill="none" className="stroke-border" strokeWidth={1} strokeDasharray="2 4" />
                )}
                <circle
                  cx={n.x}
                  cy={n.y}
                  r={n.r}
                  className={cn(n.tier === 1 ? 'fill-foreground' : 'fill-card stroke-foreground', isActive && 'stroke-[3]')}
                  strokeDasharray={n.tier === 3 ? '4 3' : undefined}
                  strokeWidth={n.tier === 1 ? 0 : 2}
                />
                <Glyph
                  x={n.x - 10}
                  y={n.y - 10}
                  width={20}
                  height={20}
                  className={n.tier === 1 ? 'stroke-background' : 'stroke-foreground'}
                  fill="none"
                  strokeWidth={1.8}
                />
                <text x={lx} y={ly} textAnchor={anchor} className="fill-foreground text-[13px] font-medium">
                  {n.name}
                </text>
                <text x={lx} y={ly + 15} textAnchor={anchor} className="fill-muted-foreground font-mono text-[11px]">
                  {!n.available ? 'not running' : n.tier === 3 ? 'not counted' : n.weight.toFixed(2)}
                </text>
              </g>
            )
          })}
        </svg>

        <ul className="flex flex-wrap gap-x-5 gap-y-1.5 text-sm text-muted-foreground">
          {tiersPresent.map((tier) => (
            <li key={tier} className="flex items-center gap-2">
              <span
                aria-hidden
                className={cn('size-3 rounded-full border-2 border-foreground', tier === 1 && 'bg-foreground', tier === 3 && 'border-dashed')}
              />
              {TIER_LABEL[tier]}
            </li>
          ))}
          <li className="flex items-center gap-2">
            <span aria-hidden className="size-3 rounded-full border-[3px] border-foreground/80 border-r-transparent" />
            Ring: measured detection rate
          </li>
        </ul>

        <ol className="grid gap-1.5 sm:grid-cols-2" aria-label="Detectors by priority">
          {nodes.map((n) => (
            <li key={n.id}>
              <button
                type="button"
                onClick={() => setSelected(n.id)}
                onMouseEnter={() => setHover(n.id)}
                onMouseLeave={() => setHover(null)}
                className={cn(
                  'flex w-full items-center gap-3 rounded-md border px-3 py-2 text-left text-sm transition-colors',
                  active?.id === n.id ? 'border-foreground/40 bg-muted' : 'hover:bg-muted/50',
                )}
              >
                <span className="grid size-6 place-items-center rounded-full border font-mono text-xs tabular-nums">{n.rank + 1}</span>
                <span className="flex-1">{n.name}</span>
                <span className="font-mono text-xs text-muted-foreground tabular-nums">{!n.available ? 'not running' : n.tier === 3 ? 'advisory' : n.weight.toFixed(2)}</span>
              </button>
            </li>
          ))}
        </ol>
      </div>

      {active ? (
        <aside className="space-y-4 rounded-xl border bg-card p-5 lg:self-start" aria-live="polite">
          <div className="space-y-1">
            <p className="text-sm text-muted-foreground">Priority {active.rank + 1} of {nodes.length}</p>
            <h3 className="text-lg font-semibold tracking-tight">{MODULE_INFO[active.id].name}</h3>
            <p className="text-sm text-muted-foreground">{TIER_LABEL[active.tier]}.</p>
          </div>
          <dl className="divide-y text-sm">
            <div className="flex justify-between py-2">
              <dt className="text-muted-foreground">Blend weight</dt>
              <dd className="font-mono tabular-nums">{active.tier === 3 ? 'not counted' : active.weight.toFixed(2)}</dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-muted-foreground">Blocks alone at</dt>
              <dd className="font-mono tabular-nums">{active.override != null && active.tier !== 3 ? active.override.toFixed(2) : 'never'}</dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-muted-foreground">Measured detection</dt>
              <dd className="font-mono tabular-nums">{active.detection != null ? formatPercent(active.detection) : 'not measured'}</dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-muted-foreground">Clean images flagged</dt>
              <dd className="font-mono tabular-nums">{active.falsePositive != null ? formatPercent(active.falsePositive) : 'not measured'}</dd>
            </div>
          </dl>
          <div className="space-y-1">
            <p className="text-sm font-medium">Cannot see</p>
            <p className="text-sm text-muted-foreground">{MODULE_INFO[active.id].blindSpot}</p>
          </div>
        </aside>
      ) : null}
    </div>
  )
}
