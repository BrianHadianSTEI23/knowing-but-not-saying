# Academic Project Website — Project 2 (`failing-safety`)

This repository's GitHub Pages site is configured to deploy directly from `main` branch root (`/`):
- Live URL: `https://brianhadianstei23.github.io/failing-safety/`
- Entry point: `../index.html` (with `../.nojekyll` for direct static serving of `paper/build/paper.pdf` and `website/assets/`)
- Static assets: `assets/css/style.css`, `assets/js/main.js`, `assets/images/fig*.png`

## Local Preview

```bash
cd /home/brian-hadian/vs-code-data/Python/failing-safety
python3 -m http.server 8001
# Open http://localhost:8001/
```
