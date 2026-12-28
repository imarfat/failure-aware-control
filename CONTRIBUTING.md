# Contributing

Contributions to improve the framework, experimental methodology, documentation and reproducibility are welcome.

## Development setup

Fork the repository and clone it locally. Follow the environment setup instructions in the [README](README.md) before installing the development dependencies.

```bash
python -m pip install -e '.[test]'
```

Run the test suite before submitting changes:

```bash
python -m pytest -q
```

## Contribution guidelines

- Keep changes focused and maintainable.
- Follow the existing code style and architecture.
- Include tests for new functionality and bug fixes.
- Document assumptions, coordinate conventions and configuration parameters.
- Update relevant documentation alongside implementation changes.
- Avoid committing generated datasets, model checkpoints and raw experiment outputs.

## Experimental standards

Experimental contributions should be reproducible and supported by recorded evidence.

- Report dataset partitions, random seeds, sample counts, baselines and evaluation metrics.
- Use separate training, calibration, validation and test datasets where applicable.
- Distinguish physical prediction errors from observation residuals.
- Specify hardware, execution device and measurement scope when reporting computational performance.
- Preserve existing benchmarks and report unsuccessful outcomes alongside improvements.
- Provide configurations and commands required to reproduce published results.

Detailed experimental procedures belong in the [experiment guide](docs/experiments.md).

## Documentation

Keep the [README](README.md) focused on system functionality, principal results and usage.

The [technical report](docs/failure-aware-control.tex) should remain consistent with the implemented mathematical formulation and evaluation protocols.

Build the report using:

```bash
latexmk -pdf -cd docs/failure-aware-control.tex
```

Verify numerical claims, figures and documentation links before submitting changes.

## Issues and pull requests

When reporting an issue, include the environment configuration, reproduction steps and relevant error output.

Pull requests should describe the motivation, implementation changes, testing performed and any measured impact on existing functionality.

For substantial architectural changes, open an issue before beginning implementation.

## License

Contributions are subject to the project's [MIT License](LICENSE).
