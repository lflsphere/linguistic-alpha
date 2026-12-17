---
name: slide-check
description: Screenshot every Slidev slide and check for overflow. Reports which slides overflow and shows their screenshots. Requires the Slidev dev server running on localhost:3030.
---

# Slide Check — Screenshot & Overflow Detection

## What it does

Takes a screenshot of every slide in the Slidev presentation and checks whether any content overflows the visible viewport (960×540). Reports findings with screenshots of problem slides.

## Prerequisites

- Slidev dev server must be running: `cd presentation && npm run dev`
- `playwright-chromium` must be installed in `presentation/`

## Procedure

### Step 1: Count slides

Navigate to `http://localhost:3030` and detect the total number of slides by checking which slide numbers return valid pages.

### Step 2: Screenshot every slide and check overflow

For each slide from 1 to N:

1. Navigate to `http://localhost:3030/{slide_number}`
2. Wait for `networkidle` + 2 seconds (Mermaid diagrams need rendering time)
3. Measure overflow: query `.slidev-layout` element and compare `scrollHeight` vs `clientHeight`
   - A slide overflows if `scrollHeight > clientHeight + 5` (5px tolerance for rounding)
4. Take a 960×540 viewport screenshot
5. Save to scratchpad as `slide_{N}.png`

Use this exact Playwright script pattern:

```javascript
const { chromium } = require('playwright-chromium');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 960, height: 540 } });

  const overflows = [];
  const total = TOTAL_SLIDES; // set after counting

  for (let num = 1; num <= total; num++) {
    await page.goto('http://localhost:3030/' + num, { waitUntil: 'networkidle' });
    await page.waitForTimeout(2000);

    const result = await page.evaluate(() => {
      const el = document.querySelector('.slidev-layout');
      if (!el) return { found: false, sH: 0, cH: 0 };
      return { found: true, sH: el.scrollHeight, cH: el.clientHeight };
    });

    const over = result.found && result.sH > result.cH + 5;
    if (over) overflows.push({ slide: num, excess: result.sH - result.cH });

    await page.screenshot({ path: `SCRATCHPAD_DIR/slide_${num}.png` });
  }

  await browser.close();

  if (overflows.length === 0) {
    console.log(`All ${total} slides fit within the viewport.`);
  } else {
    console.log(`${overflows.length} slide(s) overflow:`);
    overflows.forEach(o => console.log(`  Slide ${o.slide}: ${o.excess}px excess`));
  }
})().catch(e => console.error(e.message));
```

### Step 3: Report results

1. If **no overflows**: report "All N slides fit" and stop.
2. If **overflows detected**: for each overflowing slide:
   - Read and display the screenshot image
   - Report the slide number and how many pixels it overflows by
   - Identify what's causing the overflow (table too tall, too many items, Mermaid diagram clipped, etc.)

### Step 4: Visual spot-check (always do this)

Even if the DOM check reports no overflow, **visually inspect** the screenshots of these slide types — the DOM check can miss content that is technically within bounds but visually clipped by Mermaid's internal SVG rendering or by content pushed to the very bottom edge:

- Slides with **Mermaid diagrams** — check that all node labels are fully readable, not truncated
- Slides with **tables of 5+ rows** — check that the last row and any footer text below the table are visible
- Slides with **callout boxes below tables** — check that the callout is fully visible

Read the screenshots of these slides and report any visual issues even if the DOM says they fit.

## Important notes

- The `.slidev-layout` selector is the correct content container. Do NOT use `.slidev-page` (returns 0/0).
- Slidev viewport is exactly 960×540 pixels (16:9).
- Mermaid diagrams render asynchronously — the 2-second wait after `networkidle` is essential.
- If the dev server is not running, start it with `cd presentation && npx slidev slides.md --port 3030 &` and wait a few seconds.
