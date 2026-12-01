# Sleeper Hold scanner

Runs the Sleeper Hold scanner on US stocks every weekday after the close (GitHub Actions)
and publishes the results page with GitHub Pages.

- `sleeper_scanner.py` - the scanner
- `docs/index.html` - the results page (reads `docs/latest.json`)
- `results/` - a CSV for each day that had setups
- To run it now: Actions tab > Daily scan > Run workflow

Candidates only. Not financial advice.
