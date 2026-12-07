# Website

A static, one-page site deployed to GitHub Pages by `.github/workflows/pages.yml`, which also copies `report/main.pdf` in as `paper.pdf`. Preview locally with `cd website && python3 -m http.server`.

- `index.html` and `style.css`: the page. The design follows compositional-concepts.github.io; text is taken from the paper.
- `runviz.js`: the replay of two real runs at the top, from the network files in `featured/` (named in `featured.json`).
- `demo.js`: the simulation of the ranking rule in Method. `common.js` holds shared colour and tooltip helpers.
- `figs/`: the paper's figures, rendered from `report/figures/*.pdf` at 300 dpi (`pdftoppm -r 300 -png`), with Figure 1 split into its two panels.
- `explore/`: the run browser. Its run list is `explore/data/browse.json`; each run's files are read from `viewer/` on the Hugging Face dataset.

Rebuild the run visualizer after downloading the runs (see the Quick start in the repository's README):

```bash
PYTHONPATH=src .venv/bin/python scripts/data/build_site_runs.py hub_release/runs --upload
```
