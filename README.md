# Comparing Parliaments

**Same word, opposite effect.** A research website exploring how parliamentary language relates to the emotional tone of political speech—and asking whether France is drifting toward an American “us versus them” model before 2027.

Created for **Hi!ckathon 2026**, hosted by Hi! PARIS at ENSTA.

## Research question

How do emotions differ across parliaments, and what might explain those differences?

We compare speeches from five legislative chambers:

- French National Assembly
- French Senate
- UK House of Commons
- US Congress
- Italian Parliament

## Key takeaway

In the French and UK chambers, the collective pronoun **“we”** is associated with more positive speech. In the US Congress, the association has been negative since the 2000s.

Our answer to the question about France is **“not yet.”** Collective “we” remains associated with a more positive tone in the French Assembly, while two changes merit attention: nuance declines from 2020, and references to “they” rise from 2014.

These are patterns in parliamentary language, not predictions of election outcomes.

## Explore the site

The page opens with the three-minute research pitch. Scroll down to find:

- The project’s answer and two warning signals
- Eight figures, presented in the order of the analysis
- Key findings and a concise white-paper summary
- The project team

The graphs examine nuance and confrontation, pronoun use, emotional valence, speech length, and the Italian Parliament as an additional comparison.

## Preview locally

This is a static website built with HTML, CSS, and vanilla JavaScript. It has no build step or external runtime dependencies.

From the project directory, start a local server:

```sh
python -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000) in a browser. Serving the files locally is recommended so the video and charts load as they will when hosted.

## Deploy with GitHub Pages

1. Push the project to a GitHub repository.
2. Open **Settings → Pages** for that repository.
3. Under **Build and deployment**, choose **Deploy from a branch**.
4. Select the branch you want to publish (for example, `main`) and the `/(root)` folder, then save.

GitHub Pages will publish `index.html` and the files in `graph/`. The page uses relative asset paths, so keep the `graph/` folder beside `index.html`.

## Project files

```text
.
├── index.html
├── README.md
├── LICENSE
└── graph/
    ├── pitch_v2_3min.mp4
    ├── f6_recommended.png
    ├── fig9_staging_profiles.png
    ├── we4_pronoun_shares_over_time.png
    ├── we1_effect_on_valence_by_year.png
    ├── we_valence_retested_with_model_estimates.png
    ├── we2_why_us_differs.png
    ├── it2_left_panels_nuance_collective.png
    └── it1_we_you_effects_by_year.png
```

### Updating the media

To replace the pitch or a chart, overwrite the corresponding file in `graph/` and keep its filename. If the filename changes, update the matching source in `index.html` as well. Some figures and reported values are provisional and may be updated as the analysis is finalized.

## Methodological note

The figures report associations in parliamentary speeches; they do not establish that a word causes a change in tone. The regression analyses include controls such as speech length, negation, and other pronouns, and show confidence intervals where noted. Interpret the results in context and account for uncertainty.

## Team

- Nawfel Shik
- Léyti Jacolot
- Oscar Moreau-Hérrillard
- Rémi Pastorini
- Mouloud El Arram

## License

The project is distributed under the [MIT License](./LICENSE).
