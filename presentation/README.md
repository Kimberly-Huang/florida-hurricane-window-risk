# Course presentation

**Hurricane Wind Lab — Compact Deep Learning for 24-Hour Intensity Forecasts**

Kimberly Huang · STAT UN3108 Applied Deep Learning and AI · Fall 2026

[Slide deck (PDF)](huang_hurricane_wind_lab_slides.pdf) · [Live demo](https://hurricane-wind-lab.vercel.app) · [Technical Q&A](qa.md)

**[English speaking script and short answers (PDF)](speaker_script.pdf)** · [Editable text](speaker_script.txt)

The speaking script follows slides 1-10 with about 800 spoken words and a nine-minute target, including demonstration clicks and pauses. It includes exact demo actions, a shorter route, an offline fallback, and 20 likely questions with concise answers. Q&A is separate from the main talk. Rehearse once with a timer; actual delivery time depends on speaking pace.

The deck contains **10 main slides and 4 backup slides**. Allow approximately nine minutes for the main presentation, including a 90-second demonstration, leaving time for questions. The editable presentation supplied with the project handoff includes speaker notes and can be downloaded as PowerPoint from its viewer. The PDF includes all backup pages for offline access.

| Slides | Topic | Approximate time |
|---|---|---|
| 1–2 | Research question and selected paper result | 1 minute |
| 3 | Data and chronological evaluation | 1 minute |
| 4 | Layers, activations, parameters and ensemble | 1 minute |
| 5 | Training configuration and measured runtime | 1 minute |
| 6–7 | Accuracy and PCA experiment | 1 minute 45 seconds |
| 8 | Rapid-intensification failure | 55 seconds |
| 9 | Live demonstration | 90 seconds |
| 10 | Contributions and next experiment | 45 seconds |
| 11–14 | Training Q&A, review workload, demo fallback, references | Questions only |

## Demonstration

Open https://hurricane-wind-lab.vercel.app and select **knots** to match the slides.

1. **Strengthening:** Marco, 22 August 2020 at 12:00 UTC. Predicted next-day wind is 64.7 kt; reveal the archived 60.0 kt outcome.
2. **Sudden strengthening:** Delta, 5 October 2020 at 12:00 UTC. Predicted wind is 50.8 kt; reveal 95.0 kt. Explain why average accuracy can hide large misses.
3. **Weakening**, if time permits: Marco, 24 August 2020 at 06:00 UTC. Predicted wind is 26.4 kt; reveal 25.0 kt.

Each preset runs the actual compact ensemble. Outcomes are hidden until revealed and are not inference inputs. Cases were selected after evaluation and illustrate behavior; they are not representative performance estimates. Leave the additional research sections collapsed unless a question calls for them.

## Offline preparation

Clone the repository before class. With Node 20 or later, run `npm run dev` from `site/` and open http://127.0.0.1:8767. No dependency installation, Python server, API key, or network is needed for that local demonstration. Slide 13 contains all three outcomes if a live demonstration is unavailable.

## Sources

Slide facts are traceable to [training records](../results/training_summary.json), [test comparisons](../results/comparison.csv), [paired intervals](../results/paired_comparisons.csv), [saved forecasts](../results/test_predictions.csv), and the [experiment protocol](../protocol.md). Editable chart and table authoring callbacks are in `deck_source.mjs`.
