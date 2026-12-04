# Smart Fireguard — Live Demo Script + Backup Video Guide

**Student:** Edison
**Length target:** ~60–90 seconds inside a 5–7 min talk
**Updated:** 2026-11-29 (America/Chicago) — unified dashboard\
**Numbers spoken aloud:** Stage 7 only — windy/dense burned means from `reports/stage7_summary.csv`

---

## Before class (checklist)

1. Open Terminal in `~/Desktop/FireGuard AI`
2. Activate venv: `source .venv/bin/activate`
3. Confirm UI starts: `python run.py` → `http://127.0.0.1:8765`
4. The single FireGuard dashboard opens on **Wind toward homes**.\
5. Pre-run GA or the integrated comparison if you need it ready before the talk.\
6. Have backup video file ready on Desktop / USB / Google Drive
7. Have `docs/stage8-slides.md` exported to slides PDF (PDF backup is in `output/pdf/`)
8. Quiet notifications; charge laptop; plug in if possible

---

## Live demo path (preferred)

### Launch

```bash
cd ~/Desktop/FireGuard\ AI
source .venv/bin/activate
python run.py
```

Use the single FireGuard dashboard. See `docs/fireguard-dashboard.md` for its controls.

### Script (say this while clicking)

**0:00 — Setup (5 s)**
“I’ll show the same fire under three strategies: no barriers, random barriers, and the genetic algorithm.”

**0:05 — Incident map (15 s)**
- Keep **Calm conditions** or pick **Wind toward homes** in Settings. Point to the
  fire, forecast spread, the 12 valued buildings and the three trucks on East access.
- “These are synthetic assets. Wind and fuel shape the modeled fire outlook.”

**0:20 — Random first (30 s)**
- **Strategy → Random**, then **Play**. Trucks pick jobs at random and the
  firebreaks are random: this is the control group.
- Each truck drives the quickest open road to its job (A*; Dijkstra finds the
  same routes about twice as slowly). The red badge shows the route length.

**0:50 — Optimize (40 s)**
- **Reset**, then **Strategy → Optimize** (the GA takes about 30 s), then **Play**.
- “The GA tests firebreak layouts against the fire model. The closest truck hits
  the fire while it is small; the others defend the most threatened, most
  valuable buildings, then attack the head of the fire.”
- Read the **AI (A* · Fastest)** line as it changes (hover it for the reasons).

**1:30 — Why did it choose that? (30 s)**
- Click **Why?** → **Firebreak plan**: each GA cell sits downwind or on the flank,
  and the chart shows fitness improving each generation. **Crew decisions** lists
  every truck's choice and reason.

**2:00 — Real weather (15 s)**
- Settings → **Real weather day (FireCube)** → **2021-08-02** (the Varympompi
  fire): measured wind, humidity, rain and heat applied to the town. This resets
  the strategy to Random; choose Optimize again to compare.

**2:15 — The evidence (20 s)**
- “One run can go either way. Over 10 fire seeds in 4 conditions, Optimize lost
  less building value than Random in 32 of 40 paired runs, with 4 ties. With wind
  toward homes it cut the average loss from $54M to $21M.”
  (reports/strategy_summary.csv)

**Close the demo**
“The live coastal case is separate from our original Stage 7 experiment scenarios.
The saved multi-seed results on the slides describe those offline experiments.
This is a synthetic class demonstration, not operational dispatch guidance.”

### If GA is too slow in class

- Start GA **before** you introduce the result slide, or
- Show pre-generated chart `reports/stage7_burned.png` + a short clip of an earlier GA run, then return to live none/random only.

---

## Backup if Streamlit fails

1. Play the prepared **backup video** of the same dashboard.\
2. Or open static charts from `reports/`:

| File | Use |
| --- | --- |
| `stage7_burned.png` | Main result |
| `stage7_resources.png` | Barriers used |
| `stage7_ga_fitness_windy_as_built.png` | GA improving over generations |
| `stage7_containment_time.png` | Time-to-contain when it extinguished |

Speak the same Stage 7 numbers. Do not invent new ones from memory if the chart is visible — read the bars.

---

## How to record the backup video

Record **once** on your Mac before Dec 4. Keep it under ~2 minutes.

### Option A — QuickTime (built-in, easiest)

1. Open **QuickTime Player** → **File → New Screen Recording**
2. Select the browser window with Streamlit (or full screen)
3. Turn microphone **on** if you want narration; off if you will narrate live over the silent clip
4. Click record → run the same live script (Wind toward homes → assets/routes → random/GA strategy)\
5. Stop → **File → Export As → 1080p** (or 720p to keep file small)
6. Save as e.g. `FireGuardAI-demo-backup.mp4` on Desktop and copy to Google Drive / USB

### Option B — Screenshot toolbar

1. `Cmd + Shift + 5` → **Record Selected Portion**
2. Frame the Streamlit window
3. Same click-through as live script
4. Stop from the menu bar stop button

### Option C — Phone backup of the screen

Only if QuickTime fails: prop phone, record screen + light narration, AirDrop the file.

### Video content checklist

- [ ] Title spoken or a text slide at start: “Smart Fireguard demo — backup”
- [ ] Scenario name visible (Wind toward homes or Dense dry fuel)\
- [ ] Random → Optimize in that order
- [ ] Multi-seed result spoken (32 of 40 runs better)
- [ ] One honest sentence: class demo; no NIROPS perimeter claim
- [ ] File plays on another machine without your venv

### Suggested filename

`FireGuardAI-backup-demo-YYYYMMDD.mp4`
Example: `FireGuardAI-backup-demo-20261127.mp4`

---

## Spoken number card (print or keep on second screen)

Use **only** these Stage 7 suite means (n=3, K=8, pop=8, gens=6):

| Env | None burned | Random burned | GA burned |
| --- | ---: | ---: | ---: |
| windy_as_built | 0.369 | 0.178 ± 0.048 | 0.111 ± 0.020 |
| dense_as_built | 0.583 | 0.532 ± 0.098 | 0.397 ± 0.075 |
| calm / calm_wet | ~0.002 / ~0.001 | same ballpark | same ballpark |

Windy extras: containment ~22 (GA) vs ~28 (random); resources ~5 (GA) vs 8 (random).
Tests: **191 passed** (December 3 verification). Suite wall time ≈ **2.7 min**.
Buildings lost / forest burned (none → 1 truck → 3 trucks): homes wind 6/98% → 2/70% → 0/33%; FireCube 2021-08-02 6/100% → 2/72% → 0/23%.

If you forget a number mid-talk, say “GA ranked best on windy and dense in the multi-seed suite” and point at the slide table — do not invent a new percentage.
