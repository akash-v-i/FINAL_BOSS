# Surface brief: Aegis site (home + console)

Mode: home is **Persuade**; every screen under `/dashboard` is **Operate**.
Redesign depth: full (system and composition replaced; content, routes, API wiring kept).

## Pinned by the user (binding)

- Component vocabulary is shadcn/ui and other popular, familiar patterns (sidebar app shell, data tables, tabs, dialogs, toasts, dropdown menus, skeletons). Not bespoke widgets.
- No blue shade in dark mode. Palette and layout were delegated to the designer.
- Theme control is a standard light / dark / system menu.

## Direction contract

THESIS: Aegis is an instrument, so the page behaves like one: neutral surfaces, ruled tables, tabular figures, and colour reserved for verdicts. It refuses the category default (dark ground, a glowing chromatic accent, a bento grid of icon cards) and the earlier site's invented "live simulation".

OWN-WORLD: A hue-less neutral ramp in both modes (chroma 0), charcoal about #121212 in dark and a soft white (#fafafa) in light, never pure black, no colour cast on any surface. Geist for text, Geist Mono only for figures, hashes and code. The only chroma anywhere is risk: safe (green), flag (amber), block (red), as small badges and thin meters, never as a surface fill. Hairline borders do the framing; no shadows, no blur, no gradients. Radius 8px (0.5rem). Sentence-case labels in the body face. Icons from lucide at one stroke weight.

STORY: A reviewer arrives, sees a real scan from this server in the first viewport (the image, the five detector readings, the verdict), understands from one sentence what the product does, and can open the console or the demo. Below, the same facts in the order a method is judged: what is checked, what was measured, what it cannot do.

FIRST VIEWPORT (home, 1280x800): left, an 7-word headline, one sentence, two actions (Open console, Try the demo). Right, Figure 1: a real response from `/api/v1/gateway/demo` for a bundled sample with a hidden prompt: the image, the verdict, five ruled detector rows with scores, and the line "Real response from this server". If the API is unreachable the figure says so and shows the command to start it. Nothing in the figure is hard-coded.

FORM: Standards-document discipline from the dealt direction (seed:c89e6ba643dce59d, candidate 5, Test Method AG-1) carried as structure and typography, not decoration: numbered facts only where order matters, ruled tables, a boxed note for the limit that matters most. Raised by the declined Datamatics challenger: two inks plus one signal, every figure in one tabular column, the only picture is real data. The component vocabulary is the user's pin (shadcn), which wins where the two meet.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance

## Rules every screen follows (hallmark Floor + this contract)

- Colours and fonts only through the tokens in `src/index.css`; no literal colour or `font-family` elsewhere.
- Never `transition: all`; animate only `transform` and `opacity`; every animation has a `prefers-reduced-motion` fallback.
- No eyebrows, no tracked-capital or small-caps labels, no mono "label voice" (mono is for numbers, hashes, code only).
- No decorative status dots, no middle-dot-joined meta strings, no arrow glyphs glued to link text. State is shown with a badge and words.
- No card inside a card, no emoji icons, no hand-drawn browser or terminal windows, no gradients, no glass.
- No number the backend did not produce. Anything simulated says so in the same place it appears.
- Three font weights at most (400, 500, 600). Body 14px in the app, 16px on the home page.
- Every interactive element has a visible `:focus-visible`; every icon-only button has an accessible name.
- Honest empty, loading (skeleton), error and offline states on every screen that reads the API.
