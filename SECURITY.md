# Security policy

## Report a vulnerability

Report privately through [GitHub private vulnerability reporting](https://github.com/hupe1980/nuvec/security/advisories/new). Do not open a public issue. Include the Nuvec version, the platform and a minimal reproducer, for example the input file.

You get an acknowledgement within 3 working days and an assessment within 14 days. Fixes ship in a patch release with a GitHub security advisory and a RustSec, PyPI or npm advisory where it applies. Reporters are credited unless they ask otherwise.

## Supported versions

Only the latest release receives security fixes.

## Scope

Nuvec is built to load files it did not produce. In scope:

- parsers of untrusted input: safetensors and GGUF checkpoints, `tokenizer.json` and `config.json`, chat templates (Jinja), saved prompt caches and adapters, npy and IDX files;
- Metal and CUDA kernels: out-of-bounds reads or writes reachable from public APIs;
- the distributed transport (authentication and encryption);
- release integrity: published crates, wheels and npm packages that differ from the tagged source.

Out of scope: model outputs, denial of service by inputs the caller chose to make large (such as a 100 GB checkpoint), and issues in a dependency that do not affect Nuvec (report those upstream).

## Verify a release

Every release lists its files in `SHA256SUMS` with a CycloneDX SBOM. GitHub build provenance covers each file:

```sh
gh attestation verify nuvec-X.Y.Z.tgz --repo hupe1980/nuvec
sha256sum -c SHA256SUMS
```

crates.io, PyPI and npm receive the packages through Trusted Publishing; PyPI and npm show their provenance on the package page.
