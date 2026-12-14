# amoeba-chat

[![ci](https://github.com/mobiusdroid/amoeba-chat/actions/workflows/ci.yaml/badge.svg)](https://github.com/mobiusdroid/amoeba-chat/actions/workflows/ci.yaml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](https://github.com/mobiusdroid/amoeba-chat/blob/main/LICENSE)

A minimal, fast terminal chat client for [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
`llama-server`. Chats, memories, pasted text, files, PDFs and images, with import and
export in an open format built on OpenAI's chat format.

<img src="https://raw.githubusercontent.com/mobiusdroid/amoeba-chat/main/docs/screenshots/chat.png" alt="amoeba-chat showing a chat: a question about bubble sort and the model's reply with a syntax-highlighted Python code block" width="900">

## Why it's fast

- **No hidden model calls.** Nothing runs in the background (titles, tags, follow-up
  suggestions). The model only works when you send a message or run a command that asks it to.
- **Prompt caching works.** The prompt is always *system prompt + memories → history →
  new message*, and the start never changes between turns. llama-server then reuses its
  KV cache and only processes your new message, not the whole conversation.
- **Long chats are compacted, not silently cut.** When a chat nears the context limit,
  the model writes a summary of the conversation and the oldest messages are then sent only
  as that summary (see [Long chats](#long-chats-compaction)). The cut point then stays
  fixed. Cutting a little every turn would make every turn reprocess the whole prompt.
- **Plain-text streaming.** Tokens are printed as they arrive, with nothing re-rendered.
- **Visible timing.** After each reply a stats line shows exactly where the time went:

  ```
  [prompt 42 new + 12,310 cached tok in 0.4s · reply 230 tok at 11.8 tok/s]
  ```

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- A running `llama-server`. For images, start it with a vision model and its `--mmproj` file.
- Optional: `wl-clipboard` (Wayland) or `xclip` (X11) to paste images from the clipboard

## Installation

Install a release as a command available everywhere (recommended). Find the latest
version on the [Releases page](https://github.com/mobiusdroid/amoeba-chat/releases) and use its
tag in place of `vX.Y.Z`:

```bash
uv python install 3.11    # only if you don't have Python 3.11 or newer yet
git clone https://github.com/mobiusdroid/amoeba-chat.git
cd amoeba-chat
git checkout vX.Y.Z       # the release's tag, e.g. v0.1.0
uv tool install . --force \
  -c <(uv export --frozen --no-dev --no-emit-project --no-hashes --quiet)
amoeba --help
```

The `-c <(uv export …)` part installs exactly the dependency versions in `uv.lock`, the
ones CI checks for known vulnerabilities. A plain `uv tool install` (or installing the
wheel attached to a release) would pick the newest versions instead.

amoeba is also on PyPI as `amoeba-chat`: `uv tool install amoeba-chat` (or
`pipx install amoeba-chat`) gives you the same `amoeba` command. That's quicker, but it
gets the newest dependency versions in the same way.

To update to a newer release, check the
[Releases page](https://github.com/mobiusdroid/amoeba-chat/releases) for its notes (a release
that migrates the database can't be undone by going back to an older one). Then run this
in the `amoeba-chat` folder, and run the `uv tool install` command above again:

```bash
git fetch --tags
git checkout vX.Y.Z       # the release you want
```

To remove it: `uv tool uninstall amoeba-chat`. Your chats and config stay in
`~/.local/share/amoeba` and `~/.config/amoeba`.

If you're working on amoeba itself, add `--editable` to the `uv tool install` command so
changes to the source take effect without reinstalling.

Or run it from the project directory without installing:

```bash
uv sync --locked
uv run amoeba
```

## Configuration

Create the config file and edit it:

```bash
amoeba config          # creates ~/.config/amoeba/config.toml (prints the path)
```

The config can run a command (`editor`) and decides where your chats and API key go, so
amoeba refuses to use one that other users could change or replace. That means a file
owned by another user, or a file or any folder above it writable by others (checked up to
your home folder, like ssh does; shared folders like `/tmp` are fine). The error shows the
`chmod` that fixes it.

The most important settings:

```toml
server_url = "http://127.0.0.1:9931"
api_key = ""              # needed if llama-server uses --api-key / LLAMA_ARG_API_KEY
system_prompt = ""        # default system prompt for chats
context_limit = 0         # 0 = server's context size; lower = faster first turn on long chats
reply_reserve = 4096      # tokens kept free for the reply (at most 1/4 of the context)
auto_compact = true       # summarize older messages automatically when the context fills up
compact_at = 0.85         # ...after a reply that leaves the context this full
compact_keep = 0.35       # share of the context kept as word-for-word recent messages
summary_words = 700       # target summary length
images_kept = 1           # recent messages whose images are sent; older ones become a note
show_reasoning = false    # print the model's thinking text, dimmed
render_markdown = true    # format bold, headings, bullets and code instead of raw markdown
reply_margin = 3          # blank columns left and right of replies and of messages in history
code_theme = "monokai"    # code block colours: any Pygments style (e.g. dracula, one-dark, friendly)

[sampling]                # passed straight to llama-server
# temperature = 0.7
# max_tokens = 2048
```

Environment variables override the file:

| Variable | Overrides |
|---|---|
| `AMOEBA_URL` | `server_url` |
| `AMOEBA_API_KEY` | `api_key` (falls back to `LLAMA_ARG_API_KEY` if neither is set) |
| `AMOEBA_CONFIG` | which config file to use |

**Your llama-server requires an API key.** Without one you'll see
`server requires an API key` at startup. Put it in `api_key` or export
`AMOEBA_API_KEY`.

## Usage

```bash
amoeba                 # start a new chat (/list and /open to continue an earlier one)
amoeba new             # the same
amoeba new "Title" --system "You are a terse assistant."
amoeba open 5          # open chat #5 (or: amoeba open "sarracenia")
amoeba list            # list chats
amoeba search reverse image search
```

### Commands

Run `/help` to view all available commands and options in amoeba.

### How memories work

Memories are added to the system prompt as a list. Changing them (or the system prompt)
means the next reply reprocesses the whole prompt once. After that, caching works as
before. `/distill` and `/title` reuse the cached conversation, so they're cheap.

### Long chats (compaction)

The model only knows what's in the prompt for the current turn, and a long chat
eventually doesn't fit. amoeba handles this the way Open WebUI's compact feature does:

- **When:** after a reply that leaves the context about 85% full (`compact_at`), or
  whenever you run `/compact`.
- **What happens:** the model writes an updated summary of the whole conversation (people,
  events, decisions, open questions, plans), merging in the previous summary. After that,
  the prompt is *system prompt + memories + summary + the most recent messages word for
  word* (about 35% of the context, `compact_keep`). The full messages stay in the database
  and in exports; they're only left out of what's sent to the model.
- **In the background:** compaction starts right after the reply is shown, while you read.
  The prompt shows its progress, e.g. `[compacting: writing summary (230 words)] ›`. If you
  send your next message before it's done, the message waits for it. Ctrl+C while waiting
  cancels the compaction and leaves the chat unchanged.
- **Cost:** the request reuses the cached conversation, so the time goes into writing the
  summary (roughly `summary_words` × 1.3 tokens at your generation speed). Afterwards,
  amoeba processes the new, shorter prompt in the background too, so your next reply
  starts quickly.
- **Memory suggestions:** the same request also asks for lasting facts about you that
  aren't in your memories yet. They're queued, never saved automatically. The prompt shows
  `[2 memory suggestions: /review]`, and `/review` lets you save each one for all chats or
  this chat only, edit it, discard it or skip it.
- **Check it:** `/summary` shows what the model "remembers" from older messages. Fix
  anything wrong with `/summary edit`. `/search` still finds anything in the full history.
- **Limitation:** a summary loses detail. If something must never be forgotten, make it a
  memory (`/remember -c <text>` for this chat only).

### Images and files

- Images are sent to the model as base64 in the OpenAI image format. At startup, the info line
  shows whether the server reports vision support.
- Text files and extracted PDF text are added to your message as a fenced block labelled
  with the file name. Scanned PDFs (images only) need OCR first.
- Attachments are stored in the database with the message. Later turns include text
  attachments again; images are only sent for the most recent message that has them
  (`images_kept`), and older ones are replaced by a short note. Reading an image is slow when
  llama-server runs the vision encoder on the CPU (`--no-mmproj-offload`), and every image in
  the prompt is read again whenever the server's cache is lost. Exports always include all images.

## Importing chats and memories

`amoeba import chats` reads a JSONL file: amoeba's own export (see
[The JSONL format](#the-jsonl-format)), or any file with one OpenAI-format chat per line,
like `{"messages": [{"role": "user", "content": "..."}, ...]}`. To bring in chats from
another app, convert its export to that shape first.

```bash
amoeba import chats amoeba-chats.jsonl            # everything in the file
amoeba import chats chats.jsonl --list            # show what would be imported
amoeba import chats chats.jsonl --select          # pick chats by number
amoeba import chats chats.jsonl --match "ohio"    # only matching titles
amoeba import chats chats.jsonl --update          # replace chats already here (asks first)
amoeba import memories amoeba-memories.json       # what `amoeba export memories` wrote
```

- **Round trip:** a chat exported by amoeba comes back exactly as it was: messages,
  attachments, images, timestamps, models, reasoning and the summary.
- **Safe to run again:** a chat whose `id` is already in your database is skipped.
  Chats without an `id` get one computed from their messages, so the same file never
  adds them twice. `--update` replaces chats that are already here (messages, title,
  system prompt and summary), keeping their number and chat-only memories. It lists them
  and asks first: the file names chats by id, so it could name any of yours.
- **The file is treated as someone else's.** Without `--update` it never changes a chat
  you already have, not even to add a summary. Images must be embedded as `data:` URLs; links are never downloaded, so
  a file can't make amoeba contact a server. They're kept as placeholders. Lines that
  can't be read are listed and skipped, and the rest is imported.
- **What amoeba has no place for is skipped, with a count:** `tool` messages, tool
  calls, audio and other non-text, non-image parts, and system messages after the start
  of a chat. A `system` or `developer` message at the start becomes the chat's system
  prompt.
- **Memories** go into prompts, so `amoeba import memories` always lists the ones it would
  add, with the chat each belongs to, and asks first. It leaves out memories already
  here (same id, or the same text for the same chats) and memories you deleted. amoeba
  keeps the ids of deleted memories, not their text. It also leaves out chat-only
  memories whose chat isn't here; making them global would put them into every chat. So
  import the chats first.

## Exporting

```bash
amoeba export chats                         # all chats, amoeba's JSONL format
amoeba export chats --chat 3 --chat 7       # specific chats
amoeba export chats --format markdown -o ~/chat-archive   # .md files + images
amoeba export memories                      # memories as JSON
amoeba backup                               # one-file copy of the whole database
```

- **JSONL** (the default) is amoeba's own complete format, built on the OpenAI chat
  format that most tools read. `amoeba import chats` reads it back. See
  [The JSONL format](#the-jsonl-format) below.
- **Summaries** are included in both formats: as a `summary` field in JSONL, and as a
  section at the top in Markdown.
- **Markdown is safe to open in any viewer.** Imported chats and model replies can contain
  anything, so the export can't run HTML, load images by itself or hold `javascript:`
  links: raw HTML shows as text, images in messages become ordinary links (your own
  attached images still show), and links other than http(s), mailto and relative paths
  show as text. Code blocks are rewritten with plain ``` fences at the left margin, with
  their code exactly as written.
- **backup** copies the SQLite database, which contains every chat, attachment and memory,
  and the input history.
- **Where files go:** without `-o`, exports and backups are written to the current folder
  under names like `amoeba-backup-20261210-1530.db`. They hold your private chats, so the
  repository's `.gitignore` excludes all of these names in case you run them here.
- **Existing files are never replaced silently.** If an export or backup would replace a
  file that's already there, amoeba asks first (Enter means no). For Markdown it asks once
  if the folder already holds files with the same names. `--force` replaces without
  asking, for scripts. amoeba never writes through a symbolic link: if the output (or a
  Markdown folder) is one, it stops instead. Files are written in full under a temporary
  name and then moved into place, so a failed export leaves the old file as it was.

### The JSONL format

One chat per line, as a JSON object (format `amoeba-chat/1`). `messages` is plain OpenAI
chat format, so it can be sent as it is to llama-server, OpenAI, Ollama and most other
tools. Everything that format has no room for is in `message_meta`: one entry per message,
in the same order. It's kept apart because some APIs reject unknown fields inside messages.

```json
{"format": "amoeba-chat/1", "id": "<uuid>", "title": "Trip planning",
 "created_at": "2026-12-10T15:30:00+01:00", "updated_at": "2026-12-10T16:02:11+01:00",
 "summary": "<text, or null>", "summary_covers_messages": 12,
 "messages": [
   {"role": "system", "content": "Be brief."},
   {"role": "user", "content": [
     {"type": "text", "text": "[Attached file: notes.txt]\n```\n...\n```"},
     {"type": "text", "text": "What do you think?"},
     {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]},
   {"role": "assistant", "content": "Looks good."}],
 "message_meta": [
   {},
   {"id": "<uuid>", "created_at": "...",
    "attachments": [{"part": 0, "kind": "text", "name": "notes.txt", "mime": "text/plain"},
                    {"part": 2, "kind": "image", "name": "photo.png", "mime": "image/png"}]},
   {"id": "<uuid>", "created_at": "...", "model": "gemma-3", "reasoning": "...",
    "finish_reason": "stop", "usage": {...}, "timings": {...}}]}
```

- **Messages** are `system` (the chat's own system prompt, if it has one; its meta entry
  is `{}`), `user` and `assistant`. `content` is a string, or a list of parts when the
  message has attachments.
- **Attachments** are parts: each text file as a text part (shown to the model as
  `[Attached file: name]` and a code block), then the message itself, then images as
  data URLs. `attachments` in the meta lists which part is which file. The one part not
  listed is the message text. An image that is no longer available is a text part saying
  so, marked `"available": false`.
- **Meta fields** are all optional except `id` and `created_at`: `model` and `reasoning`
  for replies, plus what the server reported (`finish_reason`, `usage`, `timings`) and
  `interrupted` if you stopped the reply.
- **Summary:** `summary` is the compaction summary, covering the first
  `summary_covers_messages` messages (not counting the system prompt).
- **Dates** are ISO 8601 with the time zone. Each chat is exactly one line, even for
  readers that split on Unicode line separators.

`amoeba import chats` reads it back (see
[Importing chats and memories](#importing-chats-and-memories)). Converting it takes a few
lines. For example, every chat as a plain transcript:

```python
import json
for line in open("amoeba-chats.jsonl"):
    chat = json.loads(line)
    print("#", chat["title"])
    for m in chat["messages"]:
        text = m["content"] if isinstance(m["content"], str) else "\n\n".join(
            p["text"] for p in m["content"] if p["type"] == "text")
        print(f"{m['role']}: {text}\n")
```

## Where things are stored

| What | Where |
|---|---|
| Config | `~/.config/amoeba/config.toml` |
| Database (chats, attachments, memories, and input history: Up-arrow recall of the last 1000 things you typed in each chat, deleted with the chat; `input_history = false` in the config turns it off and deletes it) | `~/.local/share/amoeba/chat.db` |

## Troubleshooting

- **The first reply in a long imported chat is slow.** Everything that's sent (summary +
  recent messages) has to be processed once; watch the `processing prompt` progress. Later
  turns use the cache. A lower `context_limit` makes this faster, and with compaction the
  older part isn't lost, only summarized.
- **Generation gets slower as the context grows**, especially when llama-server keeps the
  KV cache in system RAM (`--no-kv-offload`). Smaller memories and a lower `context_limit`
  help.
- **Switching between chats** means the next reply in the other chat reprocesses its
  prompt. llama-server keeps one cached conversation per slot.
- **`server requires an API key`**: set `api_key` or `AMOEBA_API_KEY`.
- **An image seems ignored**: check `/info` for `vision True`. Without it, llama-server
  wasn't started with `--mmproj`.
- **Alt+Enter doesn't add a new line in your terminal**: press Esc, then Enter, or use `/edit`.
- **Replies contain things like `$\rightarrow$` or `$x^2$`**: that's LaTeX math, which
  many models use because chat interfaces like Open WebUI render it. A terminal can't, so
  tell the model not to use it, for example with a memory that applies to every chat:

  ```
  /remember Replies are shown in a plain-text terminal that can't render LaTeX. Never use $…$ math notation. Write symbols directly as Unicode (→, ×, ≤, ², α), and write any longer formula as plain text or in a code block.
  ```

  Or put the same text in `system_prompt` in the config.

## Development

```bash
uv run pytest            # the whole test suite
uv run pytest -k cache   # just the tests whose names match
```

The tests use a throwaway database and a fake server (`tests/conftest.py`), so they never
touch your chats or need llama-server running. The most important ones are in
`tests/test_context.py`: they check that each new turn leaves the earlier prompt
byte-for-byte identical, which is what lets llama-server reuse its cache.

[docs/ARCHITECTURE.md](https://github.com/mobiusdroid/amoeba-chat/blob/main/docs/ARCHITECTURE.md) maps the code: what each module does, how a
message travels to the server and back, and where to look when something breaks.

### Releasing

Each change gets a line under `## [Unreleased]` in [CHANGELOG.md](https://github.com/mobiusdroid/amoeba-chat/blob/main/CHANGELOG.md) as it
lands. Say so when a change migrates the database, since an older amoeba can't open it
afterwards. To release, for example, 0.2.0:

1. In `CHANGELOG.md`, rename `## [Unreleased]` to `## [0.2.0] - YYYY-MM-DD`, add a new
   empty `## [Unreleased]` above it, and update the compare links at the bottom.
2. Set `version = "0.2.0"` in `pyproject.toml`, then run `uv lock`.
3. Git add, git commit, then tag and push:

   ```bash
   git tag -a v0.2.0 -m "amoeba 0.2.0"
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

## AI Disclosure

I used Claude Code and Qwen4 to assist with developing this chat client. This was not built in a single session of "vibe coding"; this project has been a labor of love spanning weeks+ and many iterations, changes, security audits, refactoring, and so on. The LLMs involved were primarily used to write the code. I was responsible for all decision making; the programming language used, the libraries used, how imports and exports should work, the UI design, security testing, the interface functionality, how everything should work on the backend, etc. I also personally review all code produced by the LLMs.
