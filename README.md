# amoeba

A minimal, fast terminal chat client for [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
`llama-server`. Chats, memories, pasted text, files, PDFs and images, plus import from and
export to Open WebUI.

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
cd ~/Projects/amoeba
uv tool install --editable .
amoeba --help
```

`--editable` means changes to the source take effect without reinstalling. To remove it:
`uv tool uninstall amoeba`.

Or run it from the project directory without installing:

```bash
uv sync
uv run amoeba
```

## Configuration

Create the config file and edit it:

```bash
amoeba config          # creates ~/.config/amoeba/config.toml (prints the path)
```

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
amoeba                 # resume your last chat (or start one)
amoeba new             # start a new chat
amoeba new "Title" --system "You are a terse assistant."
amoeba open 5          # open chat #5 (or: amoeba open "sarracenia")
amoeba list            # list chats
amoeba search reverse image search
```

### Typing

| Key | Action |
|---|---|
| Enter | send |
| Alt+Enter (or Esc then Enter) | new line |
| Paste | multi-line paste is inserted as-is and never sent early |
| Ctrl+C | stop a reply mid-stream (the partial reply is kept), or clear the line |
| Ctrl+D | quit |
| Up / Down | input history |

To send a message that starts with `/`, begin it with `//`.

### Commands

**Chats**

| Command | What it does |
|---|---|
| `/new [title]` | start a new chat |
| `/list [n]` | recent chats (`*` = current) |
| `/open <id or title>` | switch chat |
| `/rename <title>` | rename this chat |
| `/title` | ask the model for a title |
| `/delete [id]` | delete a chat (asks first) |
| `/search <words>` | full-text search across all chats |
| `/history [n]` | show the last n messages (default 10) |
| `/system [text]` | show or set this chat's system prompt (`-` = config default, `none` = no prompt) |

**Messages**

| Command | What it does |
|---|---|
| `/edit` | write a message in your `$EDITOR` |
| `/retry` | regenerate the last reply |
| `/undo` | remove the last exchange; your text and attachments come back for editing |

**Attachments** (sent with your next message)

| Command | What it does |
|---|---|
| `/file <path> [path...]` | text, code or PDF files (PDF text is extracted) |
| `@path/to/file` | attach a file inline, anywhere in a message |
| `/image <path>` | attach an image file |
| `/image` | attach an image from the clipboard |
| `/pending` | list pending attachments |
| `/drop` | discard pending attachments |

**Memories**

| Command | What it does |
|---|---|
| `/remember <text>` | save a memory, used in every chat |
| `/remember -c <text>` | memory for this chat only |
| `/memories` | list memories |
| `/memories edit` | edit all memories in `$EDITOR` (add, change, delete) |
| `/forget <id> [id...]` | delete memories |
| `/distill` | the model suggests memories from this chat; you approve each one |

**Long chats**

| Command | What it does |
|---|---|
| `/compact` | summarize the conversation now (runs in the background) |
| `/summary` | show this chat's summary and how much it covers |
| `/summary edit` | correct the summary in `$EDITOR` |
| `/summary clear` | remove it (it's rewritten at the next compaction) |
| `/review` | approve or discard memories suggested during compaction |

**Other**

| Command | What it does |
|---|---|
| `/context` | estimated context usage, and how many older messages are sent only as the summary |
| `/context reset` | send the full history again (it's still trimmed if it doesn't fit) |
| `/export [fmt] [path]` | export this chat (`markdown`, `openwebui`, `jsonl`) |
| `/info` | server, model, context size, vision support, file locations |
| `/help`, `/quit` | |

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
```

Notes:

- **Safe to run again:** chats and memories that were already imported are skipped, and
  memories you deleted in amoeba stay deleted. `--update` re-imports chats, replacing
  their messages (and anything you added to them in amoeba) but keeping the chat's
  number and its chat-only memories.
- **Compaction summaries** that Open WebUI wrote are imported too. Running the import again
  adds them to chats imported by an older amoeba version.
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
amoeba export chats                         # all chats, Open WebUI format
amoeba export chats --chat 3 --chat 7       # specific chats
amoeba export chats --format jsonl          # one chat per line, OpenAI message format
amoeba export chats --format markdown -o ~/chat-archive   # .md files + images
amoeba export memories                      # memories as JSON
amoeba export memories --to-openwebui http://localhost:8080 --key sk-...
amoeba backup                               # one-file copy of the whole database
```

- **Summaries** are included in every format: in Open WebUI's own `contextSummary`
  field, as a `summary` field in JSONL, and as a section at the top in Markdown.
- **Open WebUI format** loads with Open WebUI's *Settings > Chats > Import Chats*. Images
  are embedded as data URLs, so the file is self-contained. Text files that came from Open
  WebUI keep their original file reference. Text files added in amoeba are inlined into
  the message so the content isn't lost.
- **Memories → Open WebUI:** Open WebUI can't import memories from a file, so
  `--to-openwebui` adds them through its API, skipping ones that already exist. Create an
  API key in Open WebUI under *Settings > Account*.
- **JSONL** is the generic format most other tools can read. Images become `image_url`
  parts with data URLs.
- **backup** copies the SQLite database, which contains every chat, attachment and memory.

## Where things are stored

| What | Where |
|---|---|
| Config | `~/.config/amoeba/config.toml` |
| Database (chats, attachments, memories) | `~/.local/share/amoeba/chat.db` |
| Input history | `~/.local/share/amoeba/input_history` |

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

## Development

```bash
uv run pytest            # the whole suite: ~180 tests, well under a second
uv run pytest -k cache   # just the tests whose names match
```

The tests use a throwaway database and a fake server (`tests/conftest.py`), so they never
touch your chats or need llama-server running. The most important ones are in
`tests/test_context.py`: they check that each new turn leaves the earlier prompt
byte-for-byte identical, which is what lets llama-server reuse its cache.
