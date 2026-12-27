# Documentation and experimental reporting

Document a change alongside the implementation it describes. Keep the [README](README.md) focused on system behaviour, principal results, limitations and the shortest reproducible workflow. Record experiment settings, commands and output formats in the [experiment guide](docs/experiments.md). Keep the [technical report](docs/failure-aware-wam.tex) consistent with the implemented equations, units and evaluation protocols.

- Describe the system in objective technical language. Omit development conversations, administrative decisions and task history from documentation, figures, configuration files and code comments.
- Distinguish implemented behaviour, measured results, illustrative calculations and proposed extensions. State whether predictions affect control or are evaluated offline.
- Report the data split, seeds, sample counts, exclusions, baseline and metric definition with each comparison. Identify the source of ground truth and distinguish encoder residuals from physical errors.
- Specify the device and measurement scope for timing and memory figures. Keep CPU and GPU results separate.
- Preserve recorded outcomes, including failures, alongside the analysis. Keep raw runs and model weights outside version control. Publish selected summaries, plots and replays with the commands needed to reproduce them.
- Use comments to explain assumptions, coordinate conventions and non-obvious implementation choices. Document configuration units and constraints where they are defined.

Check links, figure captions and numerical claims against the recorded outputs. Run `python -m pytest -q` for changes to source files. Build the report from the repository root with `latexmk -pdf -cd docs/failure-aware-wam.tex` or run `pdflatex` twice from `docs/`.
