# amoeba

[![ci](https://github.com/mobiusdroid/amoeba/actions/workflows/ci.yml/badge.svg)](https://github.com/mobiusdroid/amoeba/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A minimal, fast terminal chat client for [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
`llama-server`. Chats, memories, pasted text, files, PDFs and images, plus import from and
export to Open WebUI.

<img src="docs/screenshots/chat.png" alt="amoeba showing a chat: a question about bubble sort and the model's reply with a syntax-highlighted Python code block" width="900">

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

Install it as a command available everywhere (recommended):

```bash
uv python install 3.11    # only if you don't have Python 3.11 or newer yet
cd ~/Projects/amoeba
uv tool install --editable . --force \
  -c <(uv export --frozen --no-dev --no-emit-project --no-hashes --quiet)
amoeba --help
```

The `-c <(uv export …)` part installs exactly the dependency versions in `uv.lock`, the
ones CI checks for known vulnerabilities; a plain `uv tool install` would pick the newest
versions instead. Run the same command again after an update that changes dependencies.

`--editable` means changes to the source take effect without reinstalling. To remove it:
`uv tool uninstall amoeba`.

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
| `AMOEBA_OPENWEBUI_KEY` | Open WebUI API key for `export memories --to-openwebui` |

**Your llama-server requires an API key.** Without one you'll see
`server requires an API key` at startup. Put it in `api_key` or export
`AMOEBA_API_KEY`.

## Usage

```bash
amoeba                 # resume your last chat (or start one)
amoeba new             # start a new chat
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

Summaries that Open WebUI's compact feature wrote are imported along with the chats.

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
  adds them twice. `--update` replaces chats that are already here, keeping their number
  and chat-only memories. It lists them and asks first: the file names chats by id, so it
  could name any of yours.
- **The file is treated as someone else's.** It never adds a summary to a chat you
  already have. Images must be embedded as `data:` URLs; links are never downloaded, so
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

## Importing from Open WebUI

amoeba can read Open WebUI's export file, or Open WebUI's database directly (read-only).
It finds the data folder automatically for pip, `uv tool` and pipx installs. If it can't,
pass `--db` and `--uploads`, or set `DATA_DIR`.

```bash
# Everything, straight from Open WebUI's database (chats + memories + attachments):
amoeba import openwebui

# From an export file (Settings > Chats > Export). Memories still come from webui.db:
amoeba import openwebui chat-export-1796563644887.json

# Preview / choose:
amoeba import openwebui --list                    # show what would be imported
amoeba import openwebui --select                  # pick chats by number
amoeba import openwebui --match "sarracenia"      # only matching titles
amoeba import openwebui --no-memories             # chats only
amoeba import openwebui --no-chats                # memories only
amoeba import openwebui --user me@example.com     # one account's data (shared Open WebUI)
```

Notes:

- **Safe to run again:** chats and memories that were already imported are skipped, and
  memories you deleted in amoeba stay deleted. `--update` re-imports chats, replacing
  their messages (and anything you added to them in amoeba) but keeping the chat's
  number and its chat-only memories. With an export file or `--db`, `--update` first
  lists the chats it would replace and asks.
- **Files and databases from elsewhere:** only the `webui.db` amoeba finds by itself is
  treated as yours. An export file or a database named with `--db` could be someone else's,
  so amoeba asks before replacing chats, lists memories from a `--db` database and asks
  before adding them (memories go into every chat), and never adds their summaries to
  chats you already have.
- **Several Open WebUI accounts:** one `webui.db` holds every account's chats and
  memories. If more than one account has any, amoeba lists them and asks whose to import
  (Enter cancels), or takes `--user` with an email, username or user id. A database with
  one account imports without asking. Chats in an export file are not filtered; the
  memories that come with them from `webui.db` are.
- **Compaction summaries** that Open WebUI wrote are imported too. Running the import again
  from the `webui.db` amoeba finds by itself adds them to chats imported by an older amoeba
  version (an export file or `--db` never adds a summary to a chat that is already there).
- **Newer Open WebUI versions** keep messages in a separate `chat_message` table. Both
  layouts are supported.
- **Branches:** Open WebUI keeps every regenerated or edited version of a message as a
  branch. The branch you were last viewing becomes the amoeba conversation. The other
  branches are kept and come back when you export to Open WebUI.
- **Attachments:** Open WebUI's export file doesn't contain uploaded files, only
  references. amoeba copies the actual images and files from Open WebUI's `uploads/`
  folder into its own database.
- Reasoning and tool-call blocks in old assistant messages are stripped. Failed (empty)
  replies are skipped when sending history to the model.

## Exporting

```bash
amoeba export chats                         # all chats, amoeba's JSONL format
amoeba export chats --chat 3 --chat 7       # specific chats
amoeba export chats --format markdown -o ~/chat-archive   # .md files + images
amoeba export chats --format openwebui      # for Open WebUI's Import Chats
amoeba export memories                      # memories as JSON
amoeba export memories --to-openwebui http://localhost:8080   # asks for the API key
amoeba backup                               # one-file copy of the whole database
```

- **JSONL** (the default) is amoeba's own complete format, built on the OpenAI chat
  format that most tools read. `amoeba import chats` reads it back. See
  [The JSONL format](#the-jsonl-format) below.
- **Summaries** are included in every format: as a `summary` field in JSONL, as a section
  at the top in Markdown, and in Open WebUI's own `contextSummary` field.
- **Open WebUI format** loads with Open WebUI's *Settings > Chats > Import Chats*. Images
  are embedded as data URLs, so the file is self-contained. Text files that came from Open
  WebUI keep their original file reference. Text files added in amoeba are inlined into
  the message so the content isn't lost.
- **Memories → Open WebUI:** Open WebUI can't import memories from a file, so
  `--to-openwebui` adds them through its API, skipping ones that already exist. Only
  global memories are sent: Open WebUI has no per-chat memories, so a chat-only memory
  would apply to every chat there (`--include-chat-memories` sends them anyway). Create an
  API key in Open WebUI under *Settings > Account*; amoeba asks for it, or reads
  `AMOEBA_OPENWEBUI_KEY`. (`--key` works too, but leaves the key in your shell history.)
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

Older versions kept the input history of all chats in a separate file,
`~/.local/share/amoeba/input_history`. It is no longer used and amoeba leaves it alone; it
reminds you at startup until you delete it.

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
