# How amoeba fits together

This document maps the code for troubleshooting: which module does what, how a message
travels from the prompt to llama-server and back, what runs in the background, and where to
look when something goes wrong. Names in backticks like `context.build` are real functions:
`tests/test_architecture.py` fails if one is renamed or removed, or if a module is missing
here.

- [Modules](#modules)
- [Startup](#startup)
- [Sending a message](#sending-a-message)
- [What is sent: summary, gap and verbatim tail](#what-is-sent-summary-gap-and-verbatim-tail)
- [Background compaction](#background-compaction)
- [Showing a reply](#showing-a-reply)
- [Import and export](#import-and-export)
- [The database](#the-database)
- [If something breaks, look here](#if-something-breaks-look-here)

## Modules

Arrows point from a module to the modules it calls. `config.py` (the settings) and
`private.py` (user-only files) are used almost everywhere, so their arrows are left out.

```mermaid
flowchart TD
    user(["you, in a terminal"])
    server[("llama-server<br/>/props, /v1/chat/completions")]
    sqlite[("chat.db<br/>SQLite")]
    disk[("files on disk<br/>and the clipboard")]

    subgraph entry["Entry points"]
        cli["cli.py<br/>command line: chat, list, search,<br/>import, export, backup, config"]
        repl["repl.py<br/>the chat loop and its /commands"]
    end

    subgraph core["Chat logic"]
        context["context.py<br/>stored chat → the prompt to send,<br/>fits it into the context window"]
        compaction["compaction.py<br/>summarizes older messages,<br/>suggests memories"]
        attachments["attachments.py<br/>files, PDFs, images → attachments"]
        clipboard["clipboard.py<br/>text → the clipboard"]
    end

    subgraph io["Storage and the server"]
        db["db.py<br/>chats, messages, attachments,<br/>memories, input history, search"]
        client["client.py<br/>streams replies, size limits"]
        exporters["exporters.py<br/>JSONL, Markdown, memories files"]
        importers["importers.py<br/>reads and checks JSONL and memories"]
    end

    subgraph display["Display"]
        markdown["markdown.py<br/>streamed Markdown → ANSI colours"]
        wrap["wrap.py<br/>word wrap, safe() strips escapes"]
    end

    subgraph shared["Used everywhere"]
        config["config.py<br/>config.toml + environment"]
        private["private.py<br/>files only you can read"]
    end

    user <--> repl
    user --> cli
    cli --> repl
    cli --> client
    cli --> db
    cli --> exporters
    cli --> importers
    cli --> wrap
    repl --> context
    repl --> compaction
    repl --> attachments
    repl --> clipboard
    repl --> client
    repl --> db
    repl --> exporters
    repl --> markdown
    repl --> wrap
    compaction --> context
    compaction --> client
    compaction --> db
    context --> attachments
    context --> db
    exporters --> attachments
    exporters --> db
    importers --> attachments
    importers --> db
    attachments --> wrap
    markdown --> wrap
    client <--> server
    db <--> sqlite
    attachments --> disk
    clipboard --> disk
    exporters --> disk
    importers --> disk
```

| Module | What it does | Main entry points |
|---|---|---|
| `__main__.py` | Lets `python -m amoeba` run the command line. | |
| `cli.py` | Parses the command line. Runs `list`, `search`, `import`, `export`, `backup` and `config` itself; everything else starts the chat loop. | `cli.main` |
| `repl.py` | The interactive chat: the prompt (prompt_toolkit), every /command, sending messages, streaming replies, starting and reporting background compaction, Up-arrow history. The largest module. | `repl.Repl.run`, `repl.Repl.send`, `repl.Repl.generate`, `repl.Repl.dispatch` |
| `context.py` | Turns a stored chat into the messages sent to the model: system prompt + memories + summary, then the recent messages. Estimates tokens and decides where the verbatim part starts. | `context.build`, `context.Estimator` |
| `compaction.py` | Asks the model to summarize older messages, stores the summary, moves the start of what is sent forward, and queues memory suggestions. | `compaction.run`, `compaction.warm_cache` |
| `attachments.py` | Loads files, PDFs (pypdf) and images (from disk, or the clipboard via wl-paste or xclip), deciding what a file is by its bytes. | `attachments.from_path`, `attachments.from_clipboard` |
| `clipboard.py` | Puts text on the clipboard via wl-copy or xclip, for `/copy`. | `clipboard.copy_text` |
| `client.py` | Talks to llama-server over HTTP (httpx): `/props` for the model's details, `/v1/chat/completions` streamed. Caps how much it reads. | `client.Client.stream_chat`, `client.Client.props` |
| `db.py` | The SQLite database: schema and migrations, every read and write, full-text search, secure delete, backups. | `db.DB` |
| `exporters.py` | Writes chats as amoeba's JSONL or as Markdown, and memories as JSON. Makes Markdown exports safe to open in any viewer. | `exporters.export_jsonl`, `exporters.export_markdown`, `exporters.export_memories` |
| `importers.py` | Reads amoeba's JSONL or plain OpenAI-format chats and memories files, checking every field before anything is stored. | `importers.read_chats`, `importers.import_chats`, `importers.read_memories` |
| `markdown.py` | Renders Markdown to terminal colours as it streams in, one character at a time; code blocks are highlighted with rich. | `markdown.Renderer`, `markdown.render` |
| `wrap.py` | Word-wraps printed text and the input box. `wrap.safe` removes terminal escape sequences from any text that didn't come from amoeba. | `wrap.Wrapper`, `wrap.safe` |
| `config.py` | Loads `~/.config/amoeba/config.toml`, refuses a config file others could have changed, applies environment overrides. | `config.load`, `config.Config` |
| `private.py` | Creates files and folders only you can read, and refuses to write through symbolic links. | `private.open_private`, `private.private_dir` |

## Startup

```mermaid
flowchart TD
    start(["amoeba ..."]) --> main["cli.main<br/>parse the command line"]
    main --> load["config.load<br/>read config.toml (refused if another user owns<br/>or can change it), then AMOEBA_URL / AMOEBA_API_KEY"]
    load --> which{command?}
    which -- "config" --> writecfg["config.write_default"]
    which -- "import chats / memories" --> imp["cli.cmd_import_chats<br/>cli.cmd_import_memories"]
    which -- "export / backup" --> exp["cli.cmd_export<br/>db.DB.backup"]
    which -- "list / search" --> open1["db.DB"] --> print1["print and exit"]
    which -- "none, new, open" --> tty{interactive<br/>terminal?}
    tty -- no --> fail["exit 1"]
    tty -- yes --> open2["db.DB<br/>make the file private, create the schema<br/>or run migrations, turn on secure delete,<br/>scrub old free space if needed"]
    open2 --> conn["client.Client"]
    conn --> repl["repl.Repl.run<br/>banner (fetches /props), then the prompt loop"]
```

`amoeba` and `amoeba new` start on a new chat that isn't saved: nothing about it is in the
database until its first message is sent (`repl.Repl.save_new_chat`). `amoeba open` and
`/open` go to a saved chat.

## Sending a message

`repl.Repl.run` reads a line. A line starting with `/` is a command (`repl.Repl.dispatch`);
`//` sends a message that starts with `/`. Ctrl+D, or `exit` or `quit` alone, leaves;
Ctrl+C clears the input. Anything else is a message:

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant Repl as repl.py<br/>Repl
    participant Att as attachments.py
    participant DB as db.py
    participant Ctx as context.py
    participant Client as client.py
    participant Server as llama-server

    You->>Repl: type a message, Enter
    Repl->>Repl: send(): collect_inline() finds @paths
    Repl->>Att: from_path() for each @path
    opt any @path attached a file
        Repl->>You: list the files and ask before sending them
    end
    Repl->>Repl: wait_background(): wait for a running compaction
    opt new chat
        Repl->>DB: create_chat() (save_new_chat)
    end
    Repl->>DB: add_message(user), link the typed input, add_attachment()
    opt the chat has no title
        Repl->>DB: update_chat(): title from the message's first line
    end
    Repl->>Repl: generate()
    Repl->>Ctx: build()
    Ctx->>DB: read the chat, memories, messages, attachments
    opt the messages don't fit
        Ctx->>DB: move context_start_id forward
    end
    Ctx-->>Repl: Built: messages, budget, gap, notes
    Repl->>Client: stream_chat(messages)
    Client->>Server: POST /v1/chat/completions (stream, cache_prompt)
    loop as the reply streams in
        Server-->>Client: events
        Client-->>Repl: progress / reasoning / content
        Repl->>You: status line, or rendered and wrapped text
    end
    Client-->>Repl: done (timings, usage, finish_reason)
    Repl->>DB: add_message(assistant, reasoning, model, meta), if anything came
    Repl->>Ctx: Estimator.calibrate() from the real token count
    Repl->>Repl: maybe_compact(): start a background compaction if needed
```

What happens when it goes wrong:

- **Ctrl+C during the reply** stops it; what arrived so far is stored with
  `interrupted` in its meta (`repl.Repl.stream`).
- **The server fails** (connection, HTTP error, error event, size limit): `repl.Repl.stream`
  prints the error. Your message is already stored, so `/retry` (`repl.Repl.cmd_retry`)
  asks again.
- **Anything else raises**: `repl.Repl.run` catches it and `repl.Repl.report_error` prints
  it. If your message wasn't stored, it goes back into the prompt; the session goes on.

`/title` and `/distill` ask the model about the chat without adding the question or its
answer to the chat (`repl.Repl.ask_side_question`, which reuses the cached prompt); `/title`
then stores the title, and `/distill` the memories you approve. `/retry` deletes the last reply and calls
`repl.Repl.generate` again; `/undo` deletes the last exchange and puts your text back. `/copy`
(`repl.Repl.cmd_copy`) takes the last reply from the database, not from the screen, so it has
no margin or wrapping; only `wrap.safe` is applied.

## What is sent: summary, gap and verbatim tail

Each request is the system message, then the chat's messages from `context_start_id` on,
word for word. Older messages are only in the summary. The summary covers the messages up
to `summary_upto_id`, which can be past `context_start_id`: a compaction summarizes every
message so far, then keeps the most recent ones word for word too. `/context reset` sets
`context_start_id` back to the first message.

```mermaid
flowchart LR
    subgraph system["System message (context.system_text)"]
        direction TB
        sp["system prompt<br/>(the chat's, or the config's)"]
        mem["memories<br/>(every chat + this chat)"]
        sum["summary of older messages"]
    end
    subgraph chat["The chat's messages, oldest → newest"]
        direction LR
        covered["only in the summary"]
        gap["gap: neither summarized<br/>nor sent"]
        tail["sent word for word<br/>from context_start_id"]
    end
    covered --> gap --> tail
```

- `context.build` assembles it. If the messages no longer fit the prompt budget
  (`context.limits`: `context_limit` or the server's context size, whichever is smaller,
  minus `reply_reserve`, which is capped at a quarter of it), it moves `context_start_id`
  forward (`context.tail_start`) and stores it, so later turns keep the same beginning and
  llama-server can reuse its cache. The messages it leaves out are the **gap**
  (`context.gap_count`) until a compaction summarizes them.
- Only the last `images_kept` messages with images send them; older images become a fixed
  text note (`context.chat_items`).
- Consecutive messages with the same role are merged (`context.merge_same_role`).
- Tokens are estimated from characters (`context.Estimator`) and corrected after each reply
  from the server's real count.
- If everything is sent word for word, the summary is left out, because it would only
  repeat the messages.

The tests in `test_context.py` check that each new turn leaves the earlier prompt
byte-for-byte unchanged, which is what keeps llama-server's cache working.

## Background compaction

After a reply, `repl.Repl.maybe_compact` starts a compaction when `auto_compact` is on, none
is running, and there is a gap or the prompt and reply used `compact_at` (default 85%) of
the budget. `/compact` starts one by
hand.

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant Repl as repl.py<br/>main thread
    participant Worker as background thread<br/>(own DB and Client)
    participant Comp as compaction.py
    participant DB as db.py
    participant Server as llama-server

    Repl->>Worker: start_background(): thread + cancel event
    Repl->>You: "compacting in the background"
    Worker->>Comp: run()
    loop while there is a gap
        Comp->>Server: summary + the next part of the gap (all of it and the rest, if it fits)
        Comp->>DB: set_summary(), up to the last message covered
    end
    opt the gap pass didn't cover everything
        Comp->>Server: the prompt as sent now + the instruction (cached by the server)
        Comp->>DB: set_summary(), up to the last message
    end
    Comp->>DB: move context_start_id forward, keeping compact_keep of the budget
    Comp->>DB: add_suggestion() for new memory suggestions
    opt it worked and wasn't cancelled
        Worker->>Comp: warm_cache(): send the next prompt with a 1-token reply
    end
    Note over Repl: the prompt shows the status (refreshed every 0.5 s)
    You->>Repl: next message
    Repl->>Repl: wait_background() waits, Ctrl+C sets the cancel event
    Repl->>You: report_background() shows the result or the error
```

- The worker opens its own `db.DB` and `client.Client`: SQLite connections and the HTTP
  client aren't shared across threads.
- A message waits for the compaction (`repl.Repl.wait_background`), so it isn't stored
  halfway through and the two don't compete for the server.
- The model's reply is split into the summary and NEW MEMORIES by `compaction.parse`, which
  runs in linear time on any reply (`test_linear_parsing.py`).
- `compaction.run` reports failures and cancelling in its `compaction.Result` (server
  errors become `RuntimeError` in `compaction._ask`, then a result), and the worker turns
  any other exception into a result too, so the chat never crashes from it. Summary parts
  already stored are kept, and `/compact` finishes the rest.
- Quitting cancels a running compaction (`repl.Repl.run`).

## Showing a reply

```mermaid
flowchart LR
    server["client.Client.stream_chat<br/>content pieces"] --> md["markdown.Renderer.feed<br/>Markdown → ANSI,<br/>safe() on text,<br/>reveal() in code"]
    md --> wr["wrap.Wrapper.feed<br/>word wrap and margins,<br/>code lines left as is"]
    wr --> out(["terminal"])
    server -. "render_markdown = false" .-> safe["wrap.safe"] --> wr
```

- The renderer works one character at a time and holds back only what it can't decide yet
  (a `*` that may start bold, the start of a line that may be a heading). Streamed output
  is identical to rendering the whole text at once (`test_markdown.py`).
- Code lines are highlighted with rich (`markdown.CodeHighlighter`) and wrapped in
  `wrap.VERBATIM_START`/`wrap.VERBATIM_END` markers so the wrapper leaves them alone.
- Model text never reaches the terminal raw: escape sequences are removed and characters
  that reorder text are shown as `⟨U+202E⟩`-style markers (`wrap.safe`,
  `markdown.reveal`, `test_security.py`).
- Reasoning, shown with `show_reasoning = true`, is printed dimmed through `wrap.safe` and
  the wrapper, without Markdown.
- The input box wraps whole words too (`wrap.WordWrapProcessor`).

## Import and export

```mermaid
flowchart LR
    subgraph export["Export (amoeba export, /export)"]
        direction TB
        e1["cli.cmd_export / repl.Repl.cmd_export"] --> e2["exporters.output_paths,<br/>ask before replacing (repl.confirm_replace,<br/>via cli._may_write, which handles --force)"]
        e2 --> e3["exporters.export_jsonl<br/>exporters.export_markdown<br/>exporters.export_memories"]
        e3 --> e4[("user-only files,<br/>symbolic links refused")]
    end
    subgraph import["Import (amoeba import)"]
        direction TB
        i1[("JSONL / JSON file")] --> i2["importers.read_chats → parse_chat<br/>importers.read_memories → new_memories"]
        i2 --> i3["list, --match, --select,<br/>ask before --update replaces<br/>or memories are added"]
        i3 --> i4["importers.import_chats (one transaction per chat)<br/>importers.import_memories"]
        i4 --> i5[("chat.db")]
    end
```

- JSONL is amoeba's format `amoeba-chat/1`: `messages` is plain OpenAI chat format and
  everything else is in `message_meta` (`exporters.jsonl_chat`; the README describes the
  fields). An export imports back to the same chats (`test_import_chats.py`,
  `test_jsonl_format.py`).
- Imports treat the file as hostile: every field is checked, oversized and broken parts are
  skipped and counted, and a chat that fails halfway leaves nothing behind
  (`db.DB.transaction`).
- Chats are matched by id: importing again skips them unless `--update` is given. Memories
  deleted here aren't brought back by an older export (`db.DB.memory_id_was_deleted`).
- Markdown exports are made inert (`exporters._inert`): no HTML, images become links, and
  unsafe link targets aren't links (`test_markdown_export_safety.py`).

## The database

One SQLite file, `chat.db` in `data_dir` (by default `~/.local/share/amoeba/chat.db`), in WAL
mode with secure delete on.

```mermaid
erDiagram
    chats ||--o{ messages : "has"
    messages ||--o{ attachments : "has"
    chats |o--o{ memories : "chat-only (chat_id NULL = every chat)"
    chats |o--o{ memory_suggestions : "suggested in"
    chats ||--o{ input_history : "typed in"
    messages |o--o{ input_history : "sent by"

    chats {
        int id PK
        text uuid "stable id, used by import and export"
        text title
        text system_prompt "NULL = the config's"
        int context_start_id "first message sent word for word"
        text summary
        int summary_upto_id "last message the summary covers"
        real created_at
        real updated_at
    }
    messages {
        int id PK
        text uuid
        int chat_id FK
        text role "user or assistant"
        text content
        text reasoning
        text model
        text meta "JSON: timings, usage, finish_reason, interrupted"
    }
    attachments {
        int id PK
        int message_id FK
        text kind "text or image"
        text name
        text mime
        blob data "image bytes, NULL if no longer available"
        text text "file or PDF text"
    }
    memories {
        int id PK
        text uuid
        int chat_id FK "NULL = every chat"
        text content
    }
    memory_suggestions {
        int id PK
        int chat_id FK
        text content "waiting for /review"
    }
    input_history {
        int id PK
        int chat_id FK
        int message_id FK "the message this input sent"
        text text
    }
    state {
        text key PK "scrub_pending, deleted_memory_id:UUID"
        text value
    }
```

- `messages_fts` is a full-text index of message text, kept in step by triggers; `/search`
  and `amoeba search` use it (`db.DB.search`).
- Deleting a chat deletes its messages, attachments, chat-only memories, suggestions and
  input history (foreign keys with `ON DELETE CASCADE`). Deleting a message deletes the
  input that sent it.
- The schema version is SQLite's `user_version`. `db.DB` creates the schema or runs the
  missing `db.MIGRATIONS` when it opens the file. Migrations can't be undone: going back to an
  older amoeba after one ran isn't supported.
- The `source`, `source_id` and `raw` columns are unused leftovers (SQLite can't drop them
  without rebuilding the tables).

## If something breaks, look here

| Symptom | Where to look | Tests |
|---|---|---|
| amoeba won't start: "not using the config file" | `config._untrusted`: another user owns or can change the config file or a folder above it. The message says which and how to fix it. | `test_config.py` |
| "cannot reach …", "server requires an API key" | `client.Client.props`; `server_url`, `api_key`, `AMOEBA_URL`, `AMOEBA_API_KEY` in `config.load`. | `test_client_hostile.py`, `test_config.py` |
| A warning about an unencrypted key | `client.http_client`: an API key sent over plain HTTP to another machine. | `test_security.py` |
| A reply stops with "passed … characters" or "larger than" | The size limits `client.MAX_REPLY`, `client.MAX_EVENT` and `client.MAX_JSON`. | `test_response_limits.py` |
| A reply looks garbled or badly coloured | `markdown.Renderer` (try `render_markdown = false` to compare), then `wrap.Wrapper`. | `test_markdown.py`, `test_wrap.py` |
| Text shows `⟨U+…⟩` markers | Intended: invisible characters in code (`markdown.reveal`), or characters that reorder text anywhere (`wrap.safe`). | `test_security.py` |
| The model seems to forget earlier messages | `context.build`: what is sent; `/context` shows it. Check the summary (`/summary`) and whether there is a gap. | `test_context.py` |
| Every reply reprocesses the whole prompt (slow) | Something changes the start of the prompt each turn: `context.build`, `context.system_text`, `context.chat_items`. Switching chats or a compaction also does this, once. | `test_context.py` |
| An image is ignored | `context.chat_items` (`images_kept`), and `client.Client.vision`: the server needs `--mmproj`; `/info` shows it. | `test_context.py`, `test_client_hostile.py` |
| A file won't attach, or attaches as the wrong type | `attachments.from_bytes`, `attachments.sniff_image`, `attachments.pdf_text`; `@path` handling in `repl.collect_inline`. | `test_attachments.py`, `test_inline_attach.py` |
| `/copy` fails, or copies the wrong thing | `clipboard.copy_text` runs wl-copy or xclip; `repl.Repl.cmd_copy` picks the reply. | `test_copy.py` |
| Compaction fails, never finishes or gives a bad summary | `compaction.run`, `compaction.parse`; the result is reported by `repl.Repl.report_background`. | `test_compaction.py`, `test_linear_parsing.py` |
| A message hangs on "waiting for compaction" | `repl.Repl.wait_background` waits for the background thread; Ctrl+C cancels it. | `test_send_waits.py` |
| A command fails with "/x failed: …" | The `cmd_` method for that command in `repl.py`; the error is caught in `repl.Repl.run`. | `test_repl_errors.py` |
| Up-arrow shows the wrong things | `repl.ChatHistory` and the `input_history` table. | `test_input_history.py` |
| A new chat isn't saved, or an empty one is | `repl.Repl.save_new_chat`, `repl.Repl.not_saved`. | `test_unsaved_chat.py` |
| An import skips chats or parts | The counts and notes it prints come from `importers.parse_chat` and `importers.import_chats`. | `test_import_chats.py`, `test_import_memories.py` |
| An export won't write, or asks to replace files | `exporters.output_paths`, `cli._may_write`, `repl.confirm_replace`; symbolic links are refused by `private.refuse_link`. | `test_export_overwrite.py` |
| "database is locked", or opening is slow once | `db.DB` waits up to 30 seconds for another connection (another amoeba, or a background compaction) to finish writing. A one-time scrub after an upgrade rewrites the file (`db.DB._scrub`); if another amoeba has it open, the scrub is tried again next time. | `test_db.py` |
| Deleted text still found in the database file | `db.DB` secure delete and `db.DB._fts_secure_delete`. | `test_db.py`, `test_input_history.py` |
