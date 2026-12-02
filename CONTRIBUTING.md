# Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the
instructions provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## What to contribute

- Corrections to templates: a fact in a `verify` entry that does not hold in the pinned
  tau3-bench data, or wording that breaks the rules in [docs/templates.md](docs/templates.md).
  Add an entry to [docs/errata.md](docs/errata.md). Once the templates are frozen, a changed
  template changes the instrument.
- Fixes to code and tests: run `python -m pytest -q tests` before opening a pull request.
- Changes to the design go in the amendments log of
  [docs/preregistration.md](docs/preregistration.md), with a date; earlier sections are not
  rewritten.

Do not add model trajectories, captured reasoning, per-episode labels, or training data derived
from the templates or tasks to the repository. Results are released as aggregates only.
Regenerate [SHA256SUMS](SHA256SUMS) when you change a tracked file outside `.github/`:

```bash
git ls-files -z | grep -zv -e '^SHA256SUMS$' -e '^\.github/' | sort -z | xargs -0 sha256sum > SHA256SUMS
```

## Code analysis and dependency maintenance

The [CI workflow](.github/workflows/ci.yml) runs Ruff and credential-free tests.
The [CodeQL workflow](.github/workflows/codeql.yml) configures Python and GitHub Actions
analysis with the extended security queries on pull requests, pushes to `main`, and manual
dispatch. It does not run study episodes or require model credentials. A successful analysis
and upload, rather than the presence of the workflow alone, establishes scanning coverage.

[Dependabot](.github/dependabot.yml) checks the root Python manifest and GitHub Actions weekly.
Update `SHA256SUMS` when reviewing changes to the Python manifest, just as for other
tracked-file changes; those dependency-update PRs do not bypass the integrity check.
`SHA256SUMS` does not cover `.github/` (CI and Dependabot configuration, not study content),
so GitHub Actions updates need no change to it. Actions are pinned to full commit SHAs, and
Dependabot groups all GitHub Actions updates into one PR so that the CodeQL `init` and
`analyze` steps always move to the same version. The separately pinned tau3 environment
and tau-impossible tasks are outside these version updates. Changing those pins remains an
explicit study-maintenance decision; the root manifest is not a resolved inventory of the
external environment's installed dependencies.

Repository administrators must separately verify dependency graph and Dependabot alerts,
Dependabot security updates, secret scanning and push protection. For private repositories,
CodeQL and secret protection also require the applicable organization features. A maintainer's
inaccessible settings or empty alert list do not establish that a feature is enabled. See
[GitHub's security-setting guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-security-and-analysis-settings-for-your-repository)
and [CodeQL setup requirements](https://docs.github.com/en/code-security/how-tos/find-and-fix-code-vulnerabilities/configure-code-scanning/configuring-advanced-setup-for-code-scanning).

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of
Microsoft trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualpropertyandcopyright/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion
or imply Microsoft sponsorship. Any use of third-party trademarks or logos is subject to those
third parties' policies.
