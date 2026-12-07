# ScaledupMAS website

The project page, served by GitHub Pages from this branch (`.github/workflows/pages.yml`). Preview locally with `python3 -m http.server`.

- `index.html`, `style.css`: the page.
- `runviz.js`: the replay of two real runs at the top, from the network files in `featured/` (listed in `featured.json`).
- `demo.js`: the simulation of the ranking rule in Method. `common.js` holds shared colour and tooltip helpers.
- `figs/`: the paper's figures at 300 dpi.
- `explore/`: the run visualizer. Its run list is `explore/data/browse.json`; each run's files are read from `viewer/` in the [Hugging Face dataset](https://huggingface.co/datasets/scaledupmas-236/scaledupmas-runs).
