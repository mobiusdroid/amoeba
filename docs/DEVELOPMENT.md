# Developing amoeba

## Setup

Clone the repository and install it with `--editable` added to the `uv tool install`
command in the [README](../README.md#installation), so changes to the source take effect
without reinstalling.

Or run it from the project directory without installing:

```bash
uv sync --locked
uv run amoeba
```

## Tests

```bash
uv run pytest            # the whole test suite
uv run pytest -k cache   # just the tests whose names match
```

The tests use a throwaway database and a fake server (`tests/conftest.py`), so they never
touch your chats or need llama-server running. The most important ones are in
`tests/test_context.py`: they check that each new turn leaves the earlier prompt
byte-for-byte identical, which is what lets llama-server reuse its cache.

[ARCHITECTURE.md](ARCHITECTURE.md) maps the code: what each module does, how a message
travels to the server and back, and where to look when something breaks.

## Releasing

Each change gets a line under `## [Unreleased]` in [CHANGELOG.md](../CHANGELOG.md) as it
lands. Say so when a change migrates the database, since an older amoeba can't open it
afterwards. To release, for example, 0.2.0:

1. In `CHANGELOG.md`, rename `## [Unreleased]` to `## [0.2.0] - YYYY-MM-DD`, add a new
   empty `## [Unreleased]` above it, and update the compare links at the bottom.
2. Set `version = "0.2.0"` in `pyproject.toml`, then run `uv lock`.
3. Git add, git commit, then tag and push:

   ```bash
   git tag -a v0.2.0 -m "amoeba-chat 0.2.0"
   git push origin main v0.2.0
   ```

Pushing the tag runs `.github/workflows/release.yaml`. It checks that the tag matches the
version in `pyproject.toml`, runs the tests, builds the wheel and sdist, uploads them to
PyPI, and creates the GitHub release with the changelog section as its notes. Don't make
the release on GitHub's website: the workflow can't create a release that already exists.

If the `build` job fails, nothing was published: delete the tag
(`git push origin :refs/tags/v0.2.0` and `git tag -d v0.2.0`), fix the problem and tag
again. If the `publish` job fails after the PyPI upload, don't retag: PyPI never accepts
the same version twice. Rerun the failed job on GitHub instead (it skips files PyPI
already has), or, if the release itself is broken, release the fix as the next version.

The upload uses PyPI trusted publishing, so no API token is stored anywhere. It's set up
on PyPI under the `amoeba-chat` project's Publishing settings: owner `mobiusdroid`,
repository `amoeba-chat`, workflow `release.yaml`, environment `pypi`.
