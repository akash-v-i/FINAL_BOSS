import { useEffect, useMemo, useState } from 'react'
import { MODULE_INFO } from '@/moduleInfo'
import { MODULE_ORDER, type PolicyView } from '@/types'
import { cn } from '@/lib/utils'

type Tier = 1 | 2 | 3

interface Factor {
  id: string
  name: string
  weight: number
  /** 1: counted and able to force a block alone. 2: counted in the blend only. 3: shown, not counted. */
  tier: Tier
  angle: number
}

const W = 640
const H = 520
const CX = W / 2
const CY = H / 2
const RINGS = [115, 185, 235]
const ANGLES: Record<string, number> = {
  ocr_injection: 215,
  statistical_stego: 325,
  metadata: 90,
  dct_analysis: 150,
  cnn_stego: 30,
  pdf_structure: 270,
}

const TIER_NOTE: Record<Tier, string> = {
  1: 'Counted, and can force a block on its own',
  2: 'Counted in the blended score only',
  3: 'Shown for information, not counted',
}

function buildFactors(policy: PolicyView): Factor[] {
  const state = new Map(policy.detectors.map((d) => [d.name, d]))
  const forcing = new Set([...policy.content_match_detectors, ...policy.statistical_detectors])
  return MODULE_ORDER.map((id) => {
    const status = state.get(id)
    const outside = status?.advisory || status?.available === false
    const tier: Tier = outside ? 3 : forcing.has(id) ? 1 : 2
    return { id, name: MODULE_INFO[id].short, weight: policy.weights[id] ?? 0, tier, angle: ANGLES[id] ?? 0 }
  })
}

/** Closer to the centre means higher priority: tier first, then blend weight within a tier. */
function rankFactors(factors: Factor[]): Factor[] {
  return [...factors].sort((a, b) => a.tier - b.tier || b.weight - a.weight)
}

export function PriorityGraph({ policy }: { policy: PolicyView }) {
  const [active, setActive] = useState<string | null>(null)
  const [drawn, setDrawn] = useState(false)
  const [calm, setCalm] = useState(false)

  useEffect(() => {
    setCalm(window.matchMedia('(prefers-reduced-motion: reduce)').matches)
    const frame = requestAnimationFrame(() => setDrawn(true))
    return () => cancelAnimationFrame(frame)
  }, [])

  const { placed, tiers, radius } = useMemo(() => {
    const seen: Record<number, number> = {}
    const ranked = rankFactors(buildFactors(policy))
    const tiers = ([1, 2, 3] as const).filter((t) => ranked.some((f) => f.tier === t))
    const radius = (t: Tier) => RINGS[tiers.indexOf(t)]
    const placed = ranked.map((f) => {
      const inTier = seen[f.tier] ?? 0
      seen[f.tier] = inTier + 1
      // The first factor in a tier is the heaviest, so it sits a little nearer the centre.
      const r = radius(f.tier) - (inTier === 0 ? 10 : 0)
      const rad = (f.angle * Math.PI) / 180
      return { ...f, x: CX + r * Math.cos(rad), y: CY + r * Math.sin(rad) }
    })
    return { placed, tiers, radius }
  }, [policy])
  const maxWeight = Math.max(...placed.map((f) => f.weight), 0.01)
  // Only as tall as the outer ring and the labels, so no blank band is left around the drawing.
  const outer = RINGS[tiers.length - 1]
  const top = Math.min(CY - outer, ...placed.map((f) => (f.y > CY + 4 ? f.y - 14 : f.y - 46))) - 4
  const bottom = Math.max(CY + outer, ...placed.map((f) => (f.y > CY + 4 ? f.y + 56 : f.y + 14))) + 4

  return (
    <figure className="space-y-4">
      <svg
        viewBox={`0 ${top} ${W} ${bottom - top}`}
        role="img"
        aria-label="Graph of the five detectors around the decision. Detectors with higher priority sit closer to it."
        className="mx-auto h-auto w-full max-w-[640px]"
      >
        {tiers.map((tier) => (
          <circle
            key={tier}
            cx={CX}
            cy={CY}
            r={radius(tier)}
            fill="none"
            className="stroke-border"
            strokeDasharray={tier === 3 ? '3 5' : undefined}
          />
        ))}

        {placed.map((f, i) => {
          const dim = active !== null && active !== f.id
          const length = Math.hypot(f.x - CX, f.y - CY)
          const dashed = f.tier === 3
          return (
            <g key={f.id} className={cn('transition-opacity duration-200', dim && 'opacity-30')}>
              <line
                x1={CX}
                y1={CY}
                x2={f.x}
                y2={f.y}
                className={dashed ? 'stroke-muted-foreground/60' : 'stroke-foreground'}
                strokeWidth={1 + (f.weight / maxWeight) * 3}
                strokeDasharray={dashed ? '4 5' : length}
                strokeDashoffset={dashed || drawn || calm ? 0 : length}
                style={{ transition: calm ? 'none' : `stroke-dashoffset 0.9s cubic-bezier(0.22,1,0.36,1) ${i * 90}ms` }}
              />
              {!calm && !dashed ? (
                <circle r={2.5} className="fill-foreground">
                  <animateMotion dur={`${3.2 + i * 0.4}s`} repeatCount="indefinite" path={`M${f.x},${f.y} L${CX},${CY}`} />
                </circle>
              ) : null}
            </g>
          )
        })}

        <circle cx={CX} cy={CY} r={48} className="fill-foreground" />
        <text x={CX} y={CY - 2} textAnchor="middle" className="fill-background text-[15px] font-semibold">
          Decision
        </text>
        <text x={CX} y={CY + 15} textAnchor="middle" className="fill-background/70 text-[10px]">
          allow, flag, block
        </text>

        {placed.map((f) => {
          const dim = active !== null && active !== f.id
          const below = f.y > CY + 4
          return (
            <g
              key={f.id}
              tabIndex={0}
              role="img"
              aria-label={`${f.name}, weight ${f.weight.toFixed(2)}. ${TIER_NOTE[f.tier]}.`}
              onMouseEnter={() => setActive(f.id)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(f.id)}
              onBlur={() => setActive(null)}
              className={cn('outline-none transition-opacity duration-200', dim && 'opacity-30')}
            >
              <circle
                cx={f.x}
                cy={f.y}
                r={f.tier === 1 ? 13 : 11}
                className={f.tier === 1 ? 'fill-foreground stroke-background' : 'fill-card stroke-foreground'}
                strokeWidth={2}
                strokeDasharray={f.tier === 3 ? '3 3' : undefined}
              />
              <text x={f.x} y={f.y + (below ? 36 : -32)} textAnchor="middle" className="fill-foreground text-[14px] font-medium">
                {f.name}
              </text>
              <text
                x={f.x}
                y={f.y + (below ? 52 : -17)}
                textAnchor="middle"
                className="fill-muted-foreground font-mono text-[11px]"
              >
                {f.tier === 3 ? 'not counted' : `weight ${f.weight.toFixed(2)}`}
              </text>
            </g>
          )
        })}
      </svg>

      <figcaption className="grid gap-x-8 gap-y-2 text-sm text-muted-foreground sm:grid-cols-3">
        {tiers.map((tier) => (
          <p key={tier} className="flex items-start gap-2">
            <span
              aria-hidden
              className={cn(
                'mt-1 size-2.5 shrink-0 rounded-full border-2 border-foreground',
                tier === 1 && 'bg-foreground',
                tier === 3 && 'border-dashed',
              )}
            />
            {TIER_NOTE[tier]}
          </p>
        ))}
      </figcaption>
    </figure>
  )
}
