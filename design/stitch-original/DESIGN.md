---
name: Fund Facts
colors:
  surface: '#f8faf8'
  surface-dim: '#d8dad9'
  surface-bright: '#f8faf8'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#f2f4f2'
  surface-container: '#eceeec'
  surface-container-high: '#e6e9e7'
  surface-container-highest: '#e1e3e1'
  on-surface: '#191c1b'
  on-surface-variant: '#3e4944'
  inverse-surface: '#2e3130'
  inverse-on-surface: '#eff1ef'
  outline: '#6e7a74'
  outline-variant: '#bdc9c3'
  surface-tint: '#006b55'
  primary: '#00624d'
  on-primary: '#ffffff'
  primary-container: '#147d64'
  on-primary-container: '#c5ffe9'
  inverse-primary: '#7cd7ba'
  secondary: '#3c6756'
  on-secondary: '#ffffff'
  secondary-container: '#bcead5'
  on-secondary-container: '#416b5a'
  tertiary: '#335e52'
  on-tertiary: '#ffffff'
  tertiary-container: '#4c776a'
  on-tertiary-container: '#cefded'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#98f4d5'
  primary-fixed-dim: '#7cd7ba'
  on-primary-fixed: '#002118'
  on-primary-fixed-variant: '#00513f'
  secondary-fixed: '#bfedd8'
  secondary-fixed-dim: '#a3d0bc'
  on-secondary-fixed: '#002116'
  on-secondary-fixed-variant: '#244e3f'
  tertiary-fixed: '#beecdc'
  tertiary-fixed-dim: '#a2d0c1'
  on-tertiary-fixed: '#002019'
  on-tertiary-fixed-variant: '#224e43'
  background: '#f8faf8'
  on-background: '#191c1b'
  surface-variant: '#e1e3e1'
typography:
  display-lg:
    fontFamily: DM Sans
    fontSize: 44px
    fontWeight: '600'
    lineHeight: 52px
    letterSpacing: -0.03em
  display-lg-mobile:
    fontFamily: DM Sans
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 38px
    letterSpacing: -0.025em
  headline-lg:
    fontFamily: DM Sans
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 34px
    letterSpacing: -0.02em
  headline-lg-mobile:
    fontFamily: DM Sans
    fontSize: 22px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: -0.015em
  headline-md:
    fontFamily: DM Sans
    fontSize: 20px
    fontWeight: '500'
    lineHeight: 26px
    letterSpacing: -0.015em
  title-lg:
    fontFamily: DM Sans
    fontSize: 17px
    fontWeight: '600'
    lineHeight: 24px
    letterSpacing: -0.01em
  title-md:
    fontFamily: Inter
    fontSize: 15px
    fontWeight: '600'
    lineHeight: 22px
    letterSpacing: -0.005em
  body-lg:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 26px
    letterSpacing: -0.005em
  body-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 22px
  body-sm:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
  label-lg:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: 0.01em
  label-md:
    fontFamily: Inter
    fontSize: 11px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.04em
  code-sm:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 16px
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  gutter: 1.5rem
  gutter-mobile: 1rem
  margin: 2rem
  margin-mobile: 1rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 1rem
  space-lg: 1.5rem
  space-xl: 2.5rem
---

## Brand & Style

This design system establishes an authoritative, crystal-clear financial intelligence interface for fund analysis and RAG-driven synthesis. The aesthetic merges the approachable financial fluency of modern investment platforms with Apple-like typographic quietness and Material 3 surface rigor.

### Personality & Tone
- **Independent & Authoritative:** Non-promotional, purely factual, rigorous, and verifiable.
- **Calm & Dispassionate:** Minimalist layouts that strip away the frantic noise of market trading tools, prioritizing deep readability and comprehension.
- **Auditable & Transparent:** RAG retrieval signals (vector proximity scores, chunk references, scheme document citations) are elevated to first-class design artifacts rather than concealed debug logs.

### Design Movement
**Refined Structural Modernism:** A fusion of high-utility financial dashboard structure, subtle tonal surface layering, ultra-clean humanist geometry, and soft glass-tinted borders. The aesthetic relies on generous whitespace, restrained green accents, and crisp hairline structural elements to convey audit-grade trust.

## Colors

The palette leverages a natural botanical gradient ranging from pale mint to deep spruce, grounding the user in growth, safety, and precision.

### Functional Roles
- **Primary Emerald (`#147D64`):** Primary interactive calls-to-action, active filters, verified citation accents, and high-confidence metrics.
- **Light Mint (`#BCEAD5`):** Soft focus halos, semantic badge washes, selected state fills, and subtle data highlighting.
- **Deep Forest (`#113F34`):** Grounding contrast, key structural accents, heavy hero typography, and elevated branding surfaces.
- **Surface Hierarchy:**
  - Base Canvas (`#F8FAF8`): Off-white, soft paper-inspired backdrop preventing clinical eye fatigue.
  - Surface Container (`#FFFFFF`): Primary cards, input containers, answer blocks, and citation panels.
  - Surface Container High / Interactive (`#F0F6F3`): Hover states, active disclosure toggles, and metadata panels.
- **Typography & Details:**
  - Text Primary (`#17211D`): Deep charcoal-pine for supreme legibility.
  - Text Secondary (`#69756E`): Neutral slate-green for labels, document paths, and secondary parameters.
  - Hairline Boundaries (`#E2ECE6`): Low-contrast dividing rules and container outlines.
  - Accent / Token Border (`#CEE4D8`): Elevated borders on chips, citations, and active pill selections.
  - Warning / Advisory Refusal (`#9C5815`): Warm amber-earth used strictly for regulatory disclaimers, refusal to offer investment advice, and compliance boundaries.

## Typography

Typography acts as the bedrock for factual neutrality. **DM Sans** delivers geometric precision and quiet confidence in structural titles, while **Inter** guarantees supreme legibility across dense financial data, fund allocation percentages, and RAG narrative outputs. Monospaced metadata tokens leverage **JetBrains Mono** for chunk identifiers and vector similarity scores.

### Hierarchy & Usage
- **Hero Title (`display-lg`):** Reserved for the search hero and main fund identity headings.
- **Narrative Copy (`body-lg` / `body-md`):** Generous line height ensures effortless reading of synthesized scheme facts, performance briefs, and regulatory summaries.
- **RAG Metadata (`code-sm` / `label-md`):** Small caps, fixed-width metrics, and precise letter-spaced labels provide an engineering-grade trail of document verification.

## Layout & Spacing

The layout centers around an analytical reading column with a max width of 840px for single-stream Q&A synthesis, scaling into a 12-column asymmetric layout (65% narrative, 35% retrieval metadata) on desktop viewports.

### Grid & Responsive Behavior
- **Desktop (1024px+):** Centered container max-width of 1120px. Margins set to `space-xl` (2.5rem), with 1.5rem gutters. Complex telemetry panels (chunk lists, source document viewers) dock side-by-side or stack neatly beneath the synthesis block.
- **Tablet (768px - 1023px):** Fluid container with 2rem margins. RAG transparency sections convert to expandable accordion drawers beneath primary answers.
- **Mobile (< 768px):** Single-column vertical stream with 1rem canvas margins. High-density metrics, tags, and quick-filter pills utilize horizontal friction-free scrollbars with hidden tracks.

## Elevation & Depth

Visual hierarchy is communicated through **tonal layering and hairline containment**, eschewing harsh drop shadows for quiet, ambient luminescence.

### Elevation Levels
- **Canvas Base (Level 0):** Pure `#F8FAF8` background with no elevation.
- **Resting Container (Level 1):** `#FFFFFF` surfaces bounded by a 1px crisp outline of `#E2ECE6`. Subtle ambient shadow: `0 1px 3px rgba(17, 63, 52, 0.04), 0 1px 2px rgba(17, 63, 52, 0.02)`.
- **Raised Interactive / Card Hover (Level 2):** Elevated surface with micro-lift (`translateY(-1px)`). Shadow: `0 4px 12px rgba(17, 63, 52, 0.06), 0 2px 4px rgba(17, 63, 52, 0.03)`. Border transitions to `#CEE4D8`.
- **Search Focus / Modal Overlay (Level 3):** Grounded search bar on focus, accompanied by a dual-ring glow: `0 0 0 3px rgba(188, 234, 213, 0.6)`.
- **RAG Inspector Drawer (Inset Tonal):** Nested sub-containers inside answer modules use `#F0F6F3` fill with an inset or hairline border of `#E2ECE6` to convey internal depth without casting external shadows.

## Shapes

The design uses a balanced geometric radius (`0.5rem` / 8px baseline) that marries the sharp enterprise rigor of financial software with soft consumer touches.

### Radius Assignments
- **Input Fields & Primary Cards:** `rounded-lg` (16px / 1rem) for an approachable, self-contained feeling.
- **Suggested Query Pills & Citations:** Fully pill-shaped (`rounded-full` / 9999px) to indicate quick actionable taps.
- **Code & Vector Metadata Badges:** `rounded` (6px / 0.375rem) to preserve technical crispness.
- **Nested RAG Transparency Panel:** `rounded-md` (8px / 0.5rem) to cleanly match parent container geometry.

## Components

### 1. Search Query Input
- **Structure:** Large container (56px height) using `#FFFFFF`, wrapped in a 1px border of `#E2ECE6`.
- **Iconography:** Left-aligned minimal lens in `#147D64`; clear button and keyboard shortcut token (`⌘K`) right-aligned.
- **Focus State:** Hairline border shifts to `#147D64` with a 3px outer bloom of `#BCEAD5`.
- **Placeholder:** Styled in `#69756E` with dynamic fund-fact prompts (e.g., *"What is HDFC Top 100 Fund's AUM & expense ratio?"*).

### 2. Suggested Query Pills
- **Styling:** Pill-shaped, composed of `#FFFFFF` background with `#E2ECE6` border and `#17211D` text.
- **Hover State:** Background shifts to `#F0F6F3` with `#CEE4D8` border and subtle text color shift to `#147D64`.
- **Leading Indicator:** Miniature green prompt dot (`#147D64`, 5px) to denote prompt triggers.

### 3. Modular Synthesis & Answer Card
- **Header:** Contains the identified fund name, SEBI category tag, NAV timestamp, and a `Verified Fact Sheet` badge with a subtle checkmark.
- **Body:** Synthesized natural language formatted with high legibility (`body-lg`), with direct factual parameters (AUM, TER, Fund Manager, Inception) called out in high-contrast data blocks.
- **Inline Citations:** Numbered citation badges (e.g., `[1]`, `[2]`) in `#F0F6F3` with `#147D64` text that expand or highlight corresponding source documents upon hover.

### 4. RAG Transparency Panel (Collapsible Inspector)
- **Container:** Nested at the footer of the answer card using `#F0F6F3` background and a `#E2ECE6` top border.
- **Header Toggle:** Pill toggle displaying `Retrieval Transparency • 3 Chunks • Top Score: 0.92 cosine` with an interactive chevron.
- **Expanded Chunk Cards:** Sub-panels in `#FFFFFF` with:
  - Header: Scheme Document Name (e.g., `HDFC_Small_Cap_Factsheet_Oct2023.pdf`), Chunk ID (`#chk_8829a`), and Similarity Metric Badge (`94% Match` in emerald tint).
  - Body: Verbatim excerpt text (`code-sm` / `body-sm`) showing highlighted query matches.
  - Page Marker: Reference link to original statutory filing.

### 5. Advisory Refusal & Warning Banner
- **Container:** Styled in light warm cream (`#FDFBF7`) bordered by a soft amber-earth boundary (`#9C5815` at 20% opacity).
- **Icon & Typography:** Warning glyph and title in `#9C5815`. Copy explicitly notes: *"Fund Facts provides verified public data from Scheme Information Documents (SID) and does not provide financial advice, stock recommendations, or investment opinions."*

### 6. Interactive State Switcher
- **Design:** Compact floating segmented control or top toolbar allowing seamless switching across four testing states:
  - **Initial State:** Empty hero search with trending fact pills and recent filings.
  - **Answer State:** Populated facts card with synthesis, metric badges, and citations.
  - **Advisory Refusal State:** Query asking *"Should I invest in HDFC Defense Fund?"* returning strict compliance refusal and objective allocation facts.
  - **Error / Empty State:** Zero similarity vector match trigger prompting document re-indexing or search refinement.