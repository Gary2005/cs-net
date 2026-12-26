# CS-NET — GitHub Pages showcase

Static landing page for CS-NET. It has no build step and no external requests:
fonts, icons, screenshots and the logo are all served from this folder.

## Preview locally

From the repository root:

```powershell
python -m http.server 8765 --directory site
```

Then open <http://127.0.0.1:8765/>. Append `?lang=en` (or press the language
button) for English.

## Files

```
site/
├─ index.html                  single landing page, Chinese default + English
├─ 404.html                    static not-found page
├─ assets/
│  ├─ css/site.css             all styles and responsive rules
│  ├─ js/site.js               tabs, keyboard nav, language switch, copy button
│  ├─ img/                     real app screenshots, logo, radar artwork
│  └─ fonts/                   subsetted WOFF2: Noto Serif SC, Noto Sans SC, IBM Plex Mono
├─ og.png                      1200 × 630 social preview
└─ robots.txt / sitemap.xml
```

## Design notes

- **Direction:** tactical match dossier. Paper and ink for reading, deep green
  for the four-view reader, navy for the local-first archive, gold for the
  final action block. CT blue / T yellow / shared green come from the product's
  own map-control legend.
- **Type:** Noto Serif SC 700 / 900 for display, Noto Sans SC 400 / 600 for
  reading, IBM Plex Mono 400 / 500 for instrument labels. All fonts are
  subsetted to the characters on this page and bundled locally.
- **Motion:** one quiet hero entrance, short tab feedback and simple hovers.
  `prefers-reduced-motion` disables animation and smooth scrolling.
- **Bilingual:** Chinese is the default (`<html lang="zh-CN">`). English uses
  `?lang=en`; the choice is stored in `localStorage["csnet-landing-lang"]`.
- **No invented numbers:** every screenshot is a real capture from the v5.3.1
  app running with a local demo. Screens: `hero-ai`, `replay`, `map-control`,
  `ai-win`, `player`, `layers`, `matchups`, `library`.
- **Assets:** [logo.svg](../visualizer/static/logo.svg) is the project logo.
  `logo-light.svg` is the same mark recoloured for the dark footer. The radar
  artwork and Inferno badge are Valve game content (see the repository README).
  They are used for the project's own showcase and are not MIT-licensed.

## Publishing

`.github/workflows/pages.yml` uploads this folder with
`actions/upload-pages-artifact` and deploys it with `actions/deploy-pages`.
The GitHub Pages environment is limited to the `main` branch; `update/v5.3.1`
is also allowed while this release branch is being prepared.
