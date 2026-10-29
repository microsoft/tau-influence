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
Regenerate [SHA256SUMS](SHA256SUMS) when you change a tracked file.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of
Microsoft trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualpropertyandcopyright/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion
or imply Microsoft sponsorship. Any use of third-party trademarks or logos is subject to those
third parties' policies.
