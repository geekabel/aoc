# Working on the code

## Branches

- `develop` is the working branch. `main` holds what was released.
- One branch per task, named `feat/<task>`, `fix/<task>`, `refactor/<task>` or `docs/<task>`, created from `develop`.
- When the task is done: `make check` passes, the branch is merged into `develop` and deleted.

## Commits

Commit messages follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```
<type>(<scope>): <short description in the imperative, no capital, no period>

<body: what and why, when the title is not enough>
```

Types: `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `build`, `ci`, `chore`.
Scopes: `theory`, `io`, `fusion`, `analysis`, `artery`, `tests`, or none.
A breaking change takes `!` after the scope and a `BREAKING CHANGE:` footer.

Examples:

```
feat(analysis): split the CPM bytes of a run by object state
fix(fusion): keep an object of exactly 1 s under the cutoff law
refactor(fusion): rename the range bins of the sensors to range bands
```

## Style

The code follows [PEP 8](https://peps.python.org/pep-0008/) and [PEP 257](https://peps.python.org/pep-0257/),
checked by `ruff` (`make lint`). On top of them:

- Imports at the top of the file, never inside a function. Standard library, then third party, then `aoc`.
- One short docstring per module, class and public function: one line that says what it does, two or three
  more only when the reader needs them (a formula, a unit, a non-obvious choice). No usage examples, no task
  history, no list of options in docstrings. The README lists the commands; `--help` lists the options.
- Comments say why, not what. A comment that repeats the code is removed.
- Names say what the thing is, in plain words: `range_band`, `delay_s`, `loss_rate`; no `bin`, `tmp`, `aux`, `val`.
  A unit goes in the name when it is not obvious (`age_s`, `range_m`).
- Lines stay within 120 columns (`ruff format` does it for the code; wrap comments and docstrings by hand).
- Functions do one thing. A function above about 60 lines or a module above about 500 lines is split.
- Tests live in `tests/`, one file per module, named after what they check.
- Shell scripts (`artery-ext/scripts`) follow the [Google Shell Style Guide](https://google.github.io/styleguide/shellguide.html):
  one short script per task on top of `lib.sh`, a `--help` instead of a long header, `set -u -o pipefail`, functions
  of a few lines. A script never holds code of another language: the C++, the Python and the XML stay in their own
  files and the script copies or calls them.
- C++ in `artery-ext/aoc` follows the style of Artery; the description of a module and its parameters goes in its
  `.ned` file, as in OMNeT++, and the `.cc` keeps a short header.
- Nothing from the papers, the theory note, the results or the figures goes into this repository; they live
  in the research folder.
