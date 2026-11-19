---
name: Aegis
description: An instrument for scanning images for hidden instructions; neutral surfaces, ruled tables, tabular figures, colour reserved for verdicts.
colors:
  background: "oklch(0.985 0 0)"
  foreground: "oklch(0.18 0 0)"
  card: "oklch(1 0 0)"
  secondary: "oklch(0.955 0 0)"
  muted-foreground: "oklch(0.48 0 0)"
  border: "oklch(0.91 0 0)"
  input: "oklch(0.88 0 0)"
  ring: "oklch(0.45 0 0)"
  sidebar: "oklch(0.97 0 0)"
  sidebar-accent: "oklch(0.93 0 0)"
  safe: "oklch(0.5 0.13 150)"
  flag: "oklch(0.52 0.13 70)"
  block: "oklch(0.5 0.2 27)"
  dark-background: "oklch(0.16 0 0)"
  dark-foreground: "oklch(0.96 0 0)"
  dark-card: "oklch(0.2 0 0)"
  dark-popover: "oklch(0.23 0 0)"
  dark-secondary: "oklch(0.26 0 0)"
  dark-muted-foreground: "oklch(0.72 0 0)"
  dark-border: "oklch(1 0 0 / 11%)"
  dark-input: "oklch(1 0 0 / 15%)"
  dark-ring: "oklch(0.7 0 0)"
  dark-sidebar: "oklch(0.185 0 0)"
  dark-safe: "oklch(0.78 0.15 150)"
  dark-flag: "oklch(0.82 0.14 80)"
  dark-block: "oklch(0.72 0.18 25)"
typography:
  display:
    fontFamily: "Geist Variable, ui-sans-serif, system-ui, sans-serif"
    fontSize: "3rem"
    fontWeight: 600
    lineHeight: 1.1
    letterSpacing: "-0.025em"
  headline:
    fontFamily: "Geist Variable, ui-sans-serif, system-ui, sans-serif"
    fontSize: "1.5rem"
    fontWeight: 600
    lineHeight: 1.33
    letterSpacing: "-0.025em"
  title:
    fontFamily: "Geist Variable, ui-sans-serif, system-ui, sans-serif"
    fontSize: "1.125rem"
    fontWeight: 600
    lineHeight: 1.56
    letterSpacing: "-0.025em"
  body:
    fontFamily: "Geist Variable, ui-sans-serif, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.43
  label:
    fontFamily: "Geist Variable, ui-sans-serif, system-ui, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 500
    lineHeight: 1.33
  figure:
    fontFamily: "Geist Mono Variable, ui-monospace, SF Mono, Menlo, monospace"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.43
    fontFeature: "tabular-nums"
rounded:
  sm: "4.8px"
  md: "6.4px"
  lg: "8px"
  xl: "11.2px"
  pill: "9999px"
spacing:
  card: "16px"
  card-sm: "12px"
  page-x: "16px"
  page-x-md: "24px"
  page-y: "24px"
components:
  button-primary:
    backgroundColor: "{colors.foreground}"
    textColor: "{colors.background}"
    rounded: "{rounded.lg}"
    height: "32px"
    padding: "0 10px"
  button-outline:
    backgroundColor: "{colors.background}"
    textColor: "{colors.foreground}"
    rounded: "{rounded.lg}"
    height: "32px"
    padding: "0 10px"
  button-ghost:
    textColor: "{colors.foreground}"
    rounded: "{rounded.lg}"
    height: "32px"
    padding: "0 10px"
  input:
    textColor: "{colors.foreground}"
    rounded: "{rounded.lg}"
    height: "32px"
    padding: "4px 10px"
  card:
    backgroundColor: "{colors.card}"
    textColor: "{colors.foreground}"
    rounded: "{rounded.xl}"
    padding: "16px"
  badge-allowed:
    backgroundColor: "{colors.safe}"
    textColor: "{colors.safe}"
    rounded: "{rounded.pill}"
    height: "20px"
    padding: "2px 8px"
  badge-flagged:
    backgroundColor: "{colors.flag}"
    textColor: "{colors.flag}"
    rounded: "{rounded.pill}"
    height: "20px"
    padding: "2px 8px"
  badge-blocked:
    backgroundColor: "{colors.block}"
    textColor: "{colors.block}"
    rounded: "{rounded.pill}"
    height: "20px"
    padding: "2px 8px"
  table-head:
    textColor: "{colors.foreground}"
    height: "40px"
    padding: "0 8px"
  table-cell:
    textColor: "{colors.foreground}"
    padding: "8px"
---

# Design System: Aegis

## Overview

**Creative North Star: "The Test Instrument"**

Aegis is a measuring instrument, so the interface behaves like one. Surfaces are a hue-less neutral ramp (chroma 0) in both modes: a soft white in light, a charcoal near #121212 in dark, never pure black, and no surface carries a colour cast. Tables are ruled, figures sit in one tabular monospace column, and the page is organised the way a method is judged: what is checked, what was measured, what it cannot do.

Colour is information. The only chroma anywhere in the product is risk: safe (green), flag (amber), block (red), plus the red of a destructive action or API failure. Those appear as small badges, thin meters and tinted alert states, never as a large surface fill. The dark ground is neutral and carries no glowing accent; no blue shade exists in dark mode.

Framing is done by hairlines (borders and a 1px ring), not by shadows, blur or gradients. Component vocabulary is stock shadcn/ui (radix-nova on Tailwind v4): sidebar shell, data tables, tabs, dialogs, toasts, dropdown menus, skeletons. The product's one drawn mark is a bit-plane logo with a single flipped cell.

**Key Characteristics:**
- Neutral-only ramp in light and dark; chroma exists only as a risk verdict.
- Geist for text, Geist Mono only for figures, hashes and code, always tabular.
- Flat: hairline borders and a 10% foreground ring, no box shadows.
- 8px base radius; pill badges; thin full-round meters.
- Sentence-case labels in the body face; no eyebrows, no tracked capitals.
- Honest states: skeletons, empty states, offline alert, and "Real response from this server" provenance on shown data.
- Theme is a light / dark / system menu; the choice is stored in localStorage under `aegis-theme` and applied as `html[data-theme]`.

## Colors

A grey ramp with no hue, and three verdict colours that are the only colour in the product.

### Primary
- **Ink** (oklch(0.18 0 0) light, oklch(0.96 0 0) dark): `--primary` and `--foreground`. Default button fill, text, the sidebar's active mark. The primary action is the inverse of the ground, not a brand colour.

### Secondary (verdict colours)
- **Safe Green** (oklch(0.5 0.13 150) light, oklch(0.78 0.15 150) dark): Allowed badge, safe state.
- **Flag Amber** (oklch(0.52 0.13 70) light, oklch(0.82 0.14 80) dark): Flagged badge, advisory detector state, mid-risk meter fill.
- **Block Red** (oklch(0.5 0.2 27) light, oklch(0.72 0.18 25) dark): Blocked and Failed badges, high-risk meter fill. The `--destructive` token shares this red hue family (light oklch(0.5 0.2 27), dark oklch(0.72 0.18 25)).
- Each verdict has a `-muted` tint (`color-mix` of the verdict at 11 to 15% over transparent) used as the badge ground, with a 30% verdict border.

### Neutral
- **Soft White / Charcoal ground** (oklch(0.985 0 0) / oklch(0.16 0 0)): page background.
- **Card** (oklch(1 0 0) / oklch(0.2 0 0)); **Popover** (oklch(1 0 0) / oklch(0.23 0 0)).
- **Secondary / Muted / Accent fill** (oklch(0.955 0 0) / 0.25 to 0.27): hover rows, meter track, quiet fills.
- **Muted text** (oklch(0.48 0 0) / oklch(0.72 0 0)): descriptions, table secondary columns.
- **Hairline** (oklch(0.91 0 0) / oklch(1 0 0 / 11%)): every border; input border is oklch(0.88 0 0) / oklch(1 0 0 / 15%).
- **Sidebar** (oklch(0.97 0 0) / oklch(0.185 0 0)) with accent oklch(0.93 0 0) / oklch(0.26 0 0).
- **Focus ring** (oklch(0.45 0 0) / oklch(0.7 0 0)).
- Chart tokens (`--chart-1..5`) are a five-step grey ramp, not hues.

### Named Rules
**The Only Chroma Is Risk Rule.** If a pixel has colour, it states a verdict (safe, flag, block) or an error. Never colour a surface, link, icon or heading for decoration.
**The No Cast Rule.** Every neutral is chroma 0. Do not tint greys warm or cool, in either mode.
**The Charcoal Floor Rule.** Dark mode bottoms out at oklch(0.16 0 0). Never pure black, never a blue.
**The Neutral Meter Rule.** A score under 0.3 draws its meter in neutral (foreground at 45%). Only 0.3 and above earns amber, 0.6 and above red.

## Typography

**Display / Body Font:** Geist Variable (with ui-sans-serif, system-ui, sans-serif)
**Figure Font:** Geist Mono Variable (with ui-monospace, SF Mono, Menlo, monospace)

**Character:** One neutral grotesque carries every role; weight and size do the hierarchy. Mono appears only where digits must align or characters must be literal. Body feature settings `cv11` and `ss01` are on; headings use `text-wrap: balance`, paragraphs `text-wrap: pretty`.

### Hierarchy
- **Display** (600, 2.25rem rising to 3rem at md, tight tracking -0.025em): the home page headline only.
- **Headline** (600, 1.5rem, -0.025em): page title in `PageHeader`; description beneath at 0.875rem muted, max 65ch.
- **Title** (600, 1.125rem, -0.025em): section headings on the home page ("What was measured"). Card titles are 1rem at 500.
- **Body** (400, 0.875rem in the app, 1rem on the home page): tables, forms, descriptions; muted copy capped at 60 to 65ch.
- **Label** (500, 0.75rem, sentence case): badges, button small text (0.8rem), advisory notes.
- **Figure** (Geist Mono, `tabular-nums`, 0.875rem): scores, percentages, hashes, code and commands. Right-aligned in tables.

### Named Rules
**The Mono Is For Numbers Rule.** Geist Mono is for figures, hashes and code only. Never a label voice, never a heading.
**The Three Weights Rule.** 400, 500, 600. No others.
**The Sentence Case Rule.** No uppercase, no tracked capitals, no small caps, no eyebrow above a heading.

## Layout

A standards-document structure: single column of ruled sections, tables in place of card grids. The console is a shadcn sidebar shell with a sticky 56px header (sidebar trigger, breadcrumb, theme menu) and a main column capped at 1200px with 16px side padding (24px from md) and 24px vertical padding. The home page is a 1100px column with a 56px top bar, a two-column hero (1.1fr text, 1fr live figure) from lg, and sections spaced 64px apart. Inside cards, spacing is 16px (12px for the small size). Section stacks use 16px (`space-y-4`) and page headers allow 24px column / 12px row gaps. Detector columns collapse on mobile (the "Reads" column is hidden below md). Tables scroll horizontally inside their container rather than breaking the page, and `overflow-x: clip` guards html and body.

### Named Rules
**The Table Before Card Rule.** Comparable facts go in a ruled table. Do not build a grid of icon cards.
**The First Viewport Is Data Rule.** The only picture on the home page is a real scan from this server, with its provenance line.

## Elevation & Depth

Flat. Depth is carried by tonal layering (background, card, popover, sidebar step lighter in dark) and hairlines. Cards use `ring-1 ring-foreground/10`, not a shadow. Popovers and dialogs sit one neutral step above the card. There are no gradients, glass or blur. The only dynamic depth cue is the 1px press (`translate-y-px`) on buttons.

### Named Rules
**The Hairline Rule.** Frame with a 1px border or 10% ring. Do not add box shadows.

## Shapes

Gently rounded, not soft. Base radius is 0.5rem (8px); the scale derives from it: sm 0.6x, md 0.8x, lg 1x, xl 1.4x (cards, 11.2px), 2xl 1.8x. Buttons and inputs are 8px, cards 11.2px, badges are pills (`rounded-4xl`), meters and their tracks are fully round. Images in a figure use md (6.4px) with a hairline border. The logo is a 2.5px-radius square grid with one filled cell.

## Components

### Buttons
- **Shape:** 8px radius, 32px tall by default (xs 24, sm 28, lg 36, icon 32), 14px medium text, 16px icons.
- **Primary:** ink fill with ground-coloured text; hover drops to 80% opacity.
- **Outline:** ground fill, hairline border; hover fills muted. In dark the border is `--input` over a 30% input fill.
- **Ghost / Secondary / Link:** ghost shows muted fill on hover; secondary is the 0.955 grey; link underlines on hover. Destructive is a 10% red tint with red text, not a solid red.
- **Focus:** `border-ring` plus a 3px ring at 50%; disabled is 50% opacity.

### Cards / Containers
- **Corner Style:** 11.2px, overflow hidden.
- **Background:** card token with `ring-1 ring-foreground/10`; footer is a 50% muted band with a top border.
- **Padding:** 16px, gap 16px between parts.
- Never place a card inside a card.

### Inputs / Fields
- **Style:** 32px tall, 8px radius, hairline `--input` border, transparent ground (30% input fill in dark), placeholder in muted.
- **Focus:** border to ring colour with a 3px ring at 50%.
- **Error / Disabled:** destructive border with a 20% ring; disabled at 50% opacity.

### Tables
Rows have a bottom hairline, 40px headers at 500 weight, 8px cell padding, and a 50% muted hover. Numeric columns are right-aligned Geist Mono tabular. Long text cells opt into wrapping and muted colour.

### Verdict Badges
`DecisionBadge`: a 20px pill, 12px medium, a 12px lucide icon (CircleCheck, TriangleAlert, OctagonX) plus a word (Allowed, Flagged, Blocked), verdict text colour, verdict `-muted` fill and 30% verdict border. `Failed` uses block with CircleSlash; Queued and Scanning are neutral outline with CircleHelp. `DetectorStateBadge` shows Active and Unavailable as muted outline, Advisory in flag, Failed in block. State is always a badge with words, never a dot.

### Score Meter
A 6px round track (muted) with a fill that animates with `transform: scaleX(score)` from the left origin over 500ms ease-out (compositor-only). Exposed as `role="meter"` with an accessible name; advisory detectors render in neutral at 50% opacity. Paired with a mono tabular score value.

### Navigation
shadcn sidebar with a Wordmark (logo mark plus "Aegis" at 600), neutral accent for the active item, collapsible via a labelled trigger; breadcrumb in the sticky header; a standard light / dark / system theme dropdown at the right.

### Alerts, Empty and Loading States
Alerts are quiet neutral boxes for a note ("The limit that matters"), destructive tint for an unreachable API with the command to start it. `EmptyState` centres a 24px muted icon, a 14px medium title and a muted explanation up to 48ch. Loading uses skeletons.

## Do's and Don'ts

### Do:
- **Do** take every colour and font from the tokens in `src/index.css`; no literal colour or font-family elsewhere.
- **Do** show verdicts as a badge with an icon and a word, and a thin meter.
- **Do** set figures in Geist Mono with `tabular-nums`, right-aligned in tables.
- **Do** animate only `transform` and `opacity`, and rely on the global `prefers-reduced-motion` reset (animation and transition durations to 0.001ms).
- **Do** give every interactive element a visible `:focus-visible` (2px ring outline, 2px offset, plus the component's 3px ring) and every icon-only button an accessible name.
- **Do** state provenance next to any data from the backend, and give offline, empty and loading states.
- **Do** keep light and dark verdict colours at their separate tuned values; dark verdicts are lighter (L 0.72 to 0.82).

### Don't:
- **Don't** add a hue to any neutral, a glowing chromatic accent, a gradient, blur, glass or a box shadow.
- **Don't** fill a surface with a verdict colour; verdicts live in badges, meters and tinted alerts.
- **Don't** build a bento grid of icon cards or put a card inside a card.
- **Don't** use eyebrows, uppercase or tracked labels, mono as a label voice, status dots, middle-dot meta strings, or arrow glyphs glued to link text.
- **Don't** use `transition: all` or animate layout properties.
- **Don't** use more than the 400, 500 and 600 weights.
- **Don't** invent or hard-code a number the backend did not produce; anything simulated must say so where it appears.
- **Don't** use a blue shade in dark mode.

## Motion and elevation (added after the first record)

The home page adds a restrained layer of motion. Sections fade and lift in once on scroll (`Reveal`, opacity and transform only), the stat strip counts up once (`CountUp`), a scan beam crosses the live figure, and cards lift 2px with a soft offset shadow on hover. All of it is off under `prefers-reduced-motion`, and the hidden start state is scoped under a `.js` class so the page is visible without script. This is the one place the system uses a shadow; app screens stay flat.
