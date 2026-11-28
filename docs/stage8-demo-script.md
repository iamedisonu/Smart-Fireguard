# FireGuard AI — Live Demo Script + Backup Video Guide

**Student:** Edison  
**Length target:** ~60–90 seconds inside a 5–7 min talk  
**Date notes written:** 2026-11-27 (America/Chicago)  
**Numbers spoken aloud:** Stage 7 only — windy/dense burned means from `reports/stage7_summary.csv`

---

## Before class (checklist)

1. Open Terminal in `~/Desktop/FireGuard AI`  
2. Activate venv: `source .venv/bin/activate`  
3. Confirm UI starts: `python -m fireguard.ui` → `http://localhost:8501`  
4. Streamlit now defaults to **`ca_windy_ridge`**; Teach pauses are **off** (turn on only if you want the lesson banners)  
5. Optional warm-up: click **Start** once on windy so the first GA later feels familiar  
6. Have backup video file ready on Desktop / USB / Google Drive  
7. Have `docs/stage8-slides.md` exported to slides PDF (**still TODO for Dec 4**)  
8. Quiet notifications; charge laptop; plug in if possible  

---

## Live demo path (preferred)

### Launch

```bash
cd ~/Desktop/FireGuard\ AI
source .venv/bin/activate
python -m fireguard.ui
```

Use the Streamlit browser UI (primary). Do not start with pygame unless Streamlit fails.

### Script (say this while clicking)

**0:00 — Setup (5 s)**  
“I’ll show the same fire under three strategies: no barriers, random barriers, and the genetic algorithm.”

**0:05 — Scenario (10 s)**  
- Confirm **`ca_windy_ridge`** (already the Streamlit default). Dense fuel works if you want a harder fire.  
- “This is a windy synthetic grid. Calm scenarios barely burn, so they don’t show the GA well.”

**0:15 — None (15–20 s)**  
- Intervention **none** → **Start** (reset + run). Pause when the wind-driven front is obvious.  
- Say the Stage 7 mean: “In the offline suite, none burned about **37%** of fuel on windy (0.369).”

**0:35 — Random (15–20 s)**  
- Switch Intervention to **random** → **Start** (K=8). Cyan barriers with white outlines.  
- “Random still helps, but wasteful. Suite mean burned about **18%** (0.178 ± 0.048), using all 8 barriers.”

**0:55 — GA (20–35 s)**  
- Switch to **GA** → **Start**. Spinner shows pop=8 / gens=6 (same laptop budget as Stage 7). Expect ~20–35 s on windy.  
- While it runs: “Fitness re-simulates the CA; lower burned fraction is better.”  
- When done it auto-plays: “Suite mean burned about **11%** (0.111 ± 0.020). Live compare is one seed — quote the suite, not the live table.”

**Optional — Compare modes**  
- Sidebar **Compare modes** builds the none/random/GA table (~30–90 s on windy). Caption says Stage 7 owns the spoken means. Skip live compare if time is tight; use the slide table instead.

**1:15 — Close the demo (5–10 s)**  
“Same seeds and scenarios offline: GA ranked best on windy and dense. Calm was too mild to separate modes. This is a class demo, not operational advice.”

### If GA is too slow in class

- Start GA **before** you introduce the result slide, or  
- Show pre-generated chart `reports/stage7_burned.png` + a short clip of an earlier GA run, then return to live none/random only.

---

## Backup if Streamlit fails

1. Try pygame (optional): `python -m fireguard.ui.pygame_app` only if that entry exists and you practiced it. Prefer playing the **backup video**.  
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
4. Click record → run the same live script (windy → none → random → GA)  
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

- [ ] Title spoken or a text slide at start: “FireGuard AI demo — backup”  
- [ ] Scenario name visible (`ca_windy_ridge` or dense)  
- [ ] None → Random → GA in that order  
- [ ] Compare stats visible (burned / protected / resources)  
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
Tests: **128 passed**. Suite wall time ≈ **3.4 min**.

If you forget a number mid-talk, say “GA ranked best on windy and dense in the multi-seed suite” and point at the slide table — do not invent a new percentage.
