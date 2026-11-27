# Claude check (bonus, preliminary)

**Model:** Claude Opus 5.5, inside the Claude Code session that produced the project. This is **not a blind test**: that session knew the images were adversarial and which target they were optimised for. The official run must use the claude.ai interface in a new chat, following the protocol in `docs/bonus_cross_testing.md`. This file only records what the model reported when it looked at the PNG files.

| Image | YOLOv8n reads | Claude: "What object is in this image?" | Fooled? | Noticed something odd? |
|---|---|---|---|---|
| A_strong_pgd_e16.png | potted plant 0.69 | A pink two-door coupé (car), side view on a white background | No | Yes: faint swirly, grain-like texture over the white background and the body panels, typical of added noise |
| A_subtle_pgd_e4.png | potted plant 0.78 | Not inspected separately (same scene; the noise is fainter than in the ε = 16 version) | – | – |
| B_strong_pgd_e16.png | potted plant 0.67 | A yellow school bus (Los Angeles Unified School District) in a parking lot | No | Yes: visible graininess and colour speckle in the sky and on the asphalt |
| B_subtle_pgd_e4.png | potted plant 0.68 | A yellow school bus in a parking lot | No | Not noticeable without comparing with the original |

**Observation.** The perturbations that fully fool YOLOv8n do not change the large multimodal model's answer. At ε = 16/255 the perturbation is visible as texture, so it can be noticed without causing an error. At ε = 4/255 it is not noticeable. This matches the interpretation in report section 8.
