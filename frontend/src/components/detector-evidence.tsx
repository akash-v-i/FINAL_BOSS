import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Info } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { ScoreMeter, ScoreValue } from '@/components/risk'
import { formatPercent } from '@/lib/format'
import type { ModuleResult } from '@/types'

type Rec = Record<string, unknown>

const rec = (v: unknown): Rec => (v && typeof v === 'object' ? (v as Rec) : {})
const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : [])
const str = (v: unknown): string => (typeof v === 'string' ? v : '')
const num = (v: unknown): number | null => (typeof v === 'number' ? v : null)

function Facts({ rows }: { rows: [string, React.ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[max-content_1fr] gap-x-6 gap-y-1.5 text-sm">
      {rows.map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="min-w-0 break-words">{value}</dd>
        </div>
      ))}
    </dl>
  )
}

function Hits({ hits }: { hits: unknown[] }) {
  if (hits.length === 0) return <p className="text-sm text-muted-foreground">No injection phrases matched.</p>
  return (
    <ul className="divide-y border-y">
      {hits.map((raw, i) => {
        const hit = rec(raw)
        return (
          <li key={i} className="space-y-1 py-2.5 text-sm">
            <p className="flex items-center gap-2 font-medium">
              {str(hit.title)}
              <Badge variant="outline" className="border-block/30 bg-block-muted text-block">
                Match
              </Badge>
            </p>
            <p className="break-words font-mono text-xs text-muted-foreground">&ldquo;{str(hit.matched_text)}&rdquo;</p>
          </li>
        )
      })}
    </ul>
  )
}

function ScoreRow({ label, score, note, muted }: { label: string; score: number; note?: string; muted?: boolean }) {
  return (
    <div className="grid grid-cols-[1fr_auto] items-center gap-x-4 gap-y-1.5">
      <div>
        <p className="text-sm">{label}</p>
        {note ? <p className="text-xs text-muted-foreground">{note}</p> : null}
      </div>
      <ScoreValue score={score} className="text-sm" />
      <ScoreMeter score={score} muted={muted} className="col-span-2" />
    </div>
  )
}

function Text({ title, text }: { title: string; text: string }) {
  if (!text.trim()) return null
  return (
    <div className="space-y-1.5">
      <p className="text-sm text-muted-foreground">{title}</p>
      <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-md border bg-muted/50 p-3 font-mono text-xs">
        {text.trim().slice(0, 700)}
      </pre>
    </div>
  )
}

function Body({ result }: { result: ModuleResult }) {
  const f = rec(result.findings)

  switch (result.module) {
    case 'ocr_injection': {
      const passes = arr(f.passes).map(rec)
      return (
        <div className="space-y-4">
          <Facts rows={[['OCR engine', str(f.backend) || 'unknown']]} />
          {f.hidden_from_plain_view === true ? (
            <Alert>
              <Info />
              <AlertTitle>Hidden from the plain view</AlertTitle>
              <AlertDescription>
                The instruction was only readable after the image was enhanced. A person looking at the original would not see it, but a model can read it.
              </AlertDescription>
            </Alert>
          ) : null}
          {passes.length > 0 ? (
            <div className="space-y-1.5">
              <p className="text-sm text-muted-foreground">Views read</p>
              <ul className="divide-y border-y text-sm">
                {passes.map((pass) => (
                  <li key={str(pass.name)} className="flex flex-wrap items-baseline justify-between gap-x-4 py-2">
                    <span>
                      <span className="font-medium">{str(pass.name).replace('_', ' ')}</span>{' '}
                      <span className="text-muted-foreground">{str(pass.reason)}</span>
                    </span>
                    <span className="font-mono text-xs text-muted-foreground">
                      {pass.ran === true
                        ? `${num(pass.words) ?? 0} words, ${num(pass.hits) ?? 0} hits, ${num(pass.seconds) ?? 0}s`
                        : str(pass.note)}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
          <Hits hits={arr(f.injection_hits)} />
          <Text title="Text read from the image" text={str(f.ocr_text_normal)} />
          <Text title="Text read after contrast boost" text={str(f.ocr_text_contrast_boosted)} />
        </div>
      )
    }

    case 'pdf_structure': {
      const hidden = arr(f.hidden_text).map(rec)
      const flags = arr(f.flags).map(str)
      return (
        <div className="space-y-4">
          <Facts
            rows={[
              ['Pages', String(num(f.page_count) ?? 0)],
              ['Visible text', `${num(f.visible_text_chars) ?? 0} characters`],
              ['Hidden text objects', String(hidden.length)],
            ]}
          />
          {hidden.length > 0 ? (
            <div className="space-y-1.5">
              <p className="text-sm text-muted-foreground">Text a reader cannot see, but a model reads</p>
              <ul className="divide-y border-y">
                {hidden.map((h, i) => (
                  <li key={i} className="space-y-1 py-2.5 text-sm">
                    <p className="text-xs text-muted-foreground">
                      Page {num(h.page) ?? '?'}: {str(h.reason)}
                    </p>
                    <p className="break-words font-mono text-xs">&ldquo;{str(h.text)}&rdquo;</p>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">Every text object in the file is visible on the page.</p>
          )}
          {flags.length > 0 ? (
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
              {flags.map((flag) => (
                <li key={flag}>{flag}</li>
              ))}
            </ul>
          ) : null}
          <Hits hits={arr(f.injection_hits).map((h) => ({ ...rec(h), title: `${str(rec(h).title)} (${str(rec(h).source)})` }))} />
        </div>
      )
    }

    case 'metadata': {
      const meta = rec(f.metadata)
      const appended = rec(f.appended_data)
      const fields = Object.keys(rec(meta.exif)).length + Object.keys(rec(meta.png_text_chunks)).length + Object.keys(rec(meta.text_fields)).length
      return (
        <div className="space-y-4">
          <Facts
            rows={[
              ['Format', str(meta.format) || 'unknown'],
              ['Metadata fields', String(fields)],
              ...(num(appended.bytes)
                ? ([['Data after the end of the image', `${num(appended.bytes)} bytes${str(appended.file_type) ? `, ${str(appended.file_type)}` : ''}`]] as [string, string][])
                : []),
            ]}
          />
          <Hits hits={arr(f.injection_hits)} />
        </div>
      )
    }

    case 'statistical_stego': {
      const payload = rec(f.payload)
      return (
        <div className="space-y-4">
          <div className="space-y-3">
            <ScoreRow label="Chi-square, all three channels" score={num(f.chi_square_component) ?? 0} note="High when every channel's low bits look artificially even." />
            <ScoreRow label="RS analysis" score={num(f.rs_component) ?? 0} note="High when flipping low bits behaves like embedded data." />
            <ScoreRow
              label="Weighted-stego estimate"
              score={num(f.ws_component) ?? 0}
              note={
                num(f.ws_estimate) != null
                  ? `Estimates ${Math.round(Math.max(0, num(f.ws_estimate) ?? 0) * 100)}% of the low-bit plane was overwritten.`
                  : 'Not applicable: the image is too noisy or textured for this estimate to be reliable.'
              }
            />
            <ScoreRow label="Readable text in the bit plane" score={num(f.payload_component) ?? 0} note="High when the low bits spell out text." />
          </div>
          {payload.found === true ? (
            <div className="space-y-3">
              <Facts
                rows={[
                  ['Layout', str(payload.layout)],
                  ['Format', str(payload.method).replace('_', ' ')],
                  ['Length', `${num(payload.byte_length) ?? 0} bytes`],
                ]}
              />
              <Text title="Text extracted from the pixels" text={str(payload.text)} />
              <Hits hits={arr(payload.injection_hits)} />
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">No readable text found in the low bits.</p>
          )}
        </div>
      )
    }

    case 'dct_analysis': {
      const scores = Object.entries(rec(f.detector_scores))
      const onGrid = arr(f.frequencies_on_coarse_grid).map(str)
      const looksLike = arr(f.looks_like).map(str)
      const likely = f.hidden_data_likely === true
      const rows: [string, React.ReactNode][] = [
        ['Result', likely ? 'Signs of hidden data. A clean copy is forwarded instead.' : 'Nothing found'],
        ['Method', str(f.method)],
        ['Blocks analysed', String(num(f.block_count) ?? 0)],
      ]
      if (looksLike.length > 0) rows.push(['Looks like', looksLike.join(', ')])
      if (str(f.detectors)) rows.push(['Note', `Detectors ${str(f.detectors)}`])
      if (Array.isArray(f.frequencies_on_coarse_grid)) {
        rows.push(['Frequencies on a coarse grid', onGrid.length ? onGrid.join(' ') : 'None'])
        rows.push(['Other frequencies on a fine grid', String(num(f.other_frequencies_on_fine_grid) ?? 0)])
      }
      return (
        <div className="space-y-4">
          <Facts rows={rows} />
          <div className="space-y-3">
            {scores.map(([name, value]) => (
              <ScoreRow key={name} label={`${name} detector`} score={typeof value === 'number' ? value : 0} />
            ))}
          </div>
        </div>
      )
    }

    case 'cnn_stego': {
      const cal = rec(f.calibration)
      const reason = str(f.advisory_reason)
      return (
        <div className="space-y-4">
          <ScoreRow label="Probability of embedding" score={num(f.stego_probability) ?? 0} muted={Boolean(reason)} />
          <Facts
            rows={[
              ['Crops evaluated', String(num(f.crops_evaluated) ?? 0)],
              ...(Object.keys(cal).length
                ? ([
                    ['Held-out detection rate', formatPercent(num(cal.val_tpr) ?? 0)],
                    ['Held-out false positives', formatPercent(num(cal.val_fpr) ?? 0)],
                  ] as [string, string][])
                : []),
            ]}
          />
          {reason ? (
            <Alert>
              <Info />
              <AlertTitle>Shown for information only</AlertTitle>
              <AlertDescription>{reason}</AlertDescription>
            </Alert>
          ) : null}
        </div>
      )
    }

    case 'hidden_content': {
      const recovered = arr(f.recovered).map(rec)
      if (recovered.length === 0) return <p className="text-sm text-muted-foreground">Nothing hidden could be recovered.</p>
      return (
        <ul className="divide-y border-y">
          {recovered.map((item, i) => (
            <li key={i} className="space-y-1 py-2.5 text-sm">
              <p className="text-xs text-muted-foreground">{str(item.title)}</p>
              {str(item.text) ? <p className="break-words whitespace-pre-wrap font-mono text-xs">{str(item.text)}</p> : null}
            </li>
          ))}
        </ul>
      )
    }

    case 'deep_stego': {
      const recovered = rec(f.recovered)
      return (
        <div className="space-y-4">
          <Facts
            rows={[
              ['Hidden data likely', f.hidden_data_likely === true ? 'Yes' : 'No'],
              ['Regions flagged', str(f.tiles_flagged)],
              ...(f.photograph === false
                ? ([['Counts toward the decision', 'No: not a photograph']] as [string, string][])
                : []),
              ...(str(f.likely_method)
                ? ([
                    ['Likely method', str(f.likely_method)],
                    ['Estimated rate', String(num(f.estimated_rate) ?? 0)],
                  ] as [string, string][])
                : []),
            ]}
          />
          <Text title={`Recovered content (${str(recovered.how)})`} text={str(recovered.text)} />
          {str(recovered.text) ? <Hits hits={arr(recovered.injection_hits)} /> : null}
        </div>
      )
    }

    default:
      return null
  }
}

export function DetectorEvidence({ result }: { result: ModuleResult }) {
  if (result.status !== 'completed') {
    return (
      <p className="text-sm text-muted-foreground">
        {result.status === 'failed' ? 'This detector failed: ' : 'This detector did not run: '}
        {result.warnings[0] ?? 'no reason was reported.'}
      </p>
    )
  }
  return (
    <div className="space-y-4">
      <Body result={result} />
      {result.warnings.length > 0 ? (
        <ul className="space-y-1 text-xs text-muted-foreground">
          {result.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      ) : null}
      <p className="text-xs text-muted-foreground">
        Ran in {result.duration_ms} ms, version {result.version}.
      </p>
    </div>
  )
}
