# Changelog

All notable changes to amoeba are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and amoeba uses
[Semantic Versioning](https://semver.org/). Releases that migrate the database say so,
because an older amoeba can't open the database afterwards.

## [Unreleased]

- Added `/copy`, which puts the last reply on the clipboard as Markdown, without the margin
  and line wrapping
- Changed `amoeba` to `amoeba-chat` in the intro banner

## [0.1.1] - 2026-12-13

### Added

- Releases are published to PyPI as `amoeba-chat` (`uv tool install amoeba-chat`); the
  command is still `amoeba`.

### Changed

- The package is now named `amoeba-chat`, and the repository moved to
  `github.com/mobiusdroid/amoeba-chat`. If you installed 0.1.0, run
  `uv tool uninstall amoeba` before installing this release. Your chats and config are
  kept.

## [0.1.0] - 2026-12-11

First release.

### Added

- Terminal chat client for llama.cpp's `llama-server`, with replies streamed as they arrive
  and a stats line showing prompt, cache and generation timing after each reply.
- Prompts built so llama-server's KV cache is reused between turns.
- Automatic and manual (`/compact`) compaction of long chats into a summary, run in the
  background, with `/summary` to view or edit it.
- Memories for all chats or a single chat, and memory suggestions from compaction to review
  with `/review`.
- Text files, PDFs and images as attachments, including images pasted from the clipboard.
- Markdown rendering of replies, with syntax-highlighted code blocks (`code_theme`).
- Chat list, search, and per-chat input history.
- `amoeba export chats` to amoeba's JSONL format (`amoeba-chat/1`, built on OpenAI's chat
  format) or Markdown, `amoeba export memories`, and `amoeba backup`.
- `amoeba import chats` for amoeba JSONL and OpenAI-format chats, and
  `amoeba import memories`.

[Unreleased]: https://github.com/mobiusdroid/amoeba-chat/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/mobiusdroid/amoeba-chat/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/mobiusdroid/amoeba-chat/releases/tag/v0.1.0
