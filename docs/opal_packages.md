# Opal software and availability

Opal methods are provided as a separate code-only package in the [opal directory](https://github.com/khsoon97/Analysis_script/tree/main/opal) of this repository. They are independent of the CODEX/scRNA reference and Figure-replay tools. This separation does not authorize data disclosure: patient-level survival or clinical records, immune-cell proportions, cell coordinates, images, and individual-level outputs remain excluded. Access to study data is managed separately by the corresponding authors under the applicable sharing conditions. The Opal README documents the supported methods, input schemas and commands; no study observations are included.

The reviewed Opal analysis/plotting scripts directly import the following third-party packages:

- NumPy
- pandas
- SciPy
- scikit-learn (`sklearn`)
- statsmodels
- Matplotlib

This list was derived from imports in the reviewed Opal scripts. It is not a list of every package installed in the workstation environment and is not a historical version lockfile. In particular, no `lifelines` or `python-pptx` usage is asserted: survival plotting used project-local implementation code and Matplotlib, and presentation assembly is distinct from statistical analysis. Python standard-library modules are omitted.
