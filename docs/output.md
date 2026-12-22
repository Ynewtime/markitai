---
website: false
---

# Output assembly and ownership

The core separates format extraction from output assembly: resolving titles, building frontmatter, normalizing Markdown, naming URLs, writing assets, and coordinating atomic file ownership.

## Ordinary and pure output

- **Frontmatter order:** `title`, `source`, `author`, `authors`, `language`, `publisher`, `date`, `site`, `published`, `canonical_url`, `description`, `tags`, `markitai_processed`, `fetch_strategy`, then remaining keys alphabetically. YAML-1.1 ambiguous strings (timestamps, booleans, numbers, null) are single-quoted. Web addresses render as readable IRIs (non-ASCII UTF-8 unescaped; ASCII escapes and hosts preserved). EPUB keeps `authors`, `language`, `publisher`, `date`, and `description`.
- **`word_count`:** Every document with generated frontmatter has one, counted last in the body as written, so the base and `.llm.md` files each carry their own; a count from a remote reader or an older cache entry is replaced. It counts what a reader sees: link text, table cells, code and footnotes, but not addresses behind links, pictures and their descriptions, comments, HTML tags, fence languages or a source file's own frontmatter. Each CJK character is one word; elsewhere a contraction, hyphenated word, identifier, decimal, grouped number or written-out address is one. `--pure` and `--text-only` output has none. HTML extraction thresholds use a separate, coarser counter.
- **Title resolution:** Reader title → first heading → source stem (strips markup/escapes; skips non-names like `<2` letters, `>70%` digits, `Page N`, `Untitled`, `Document1`). CSV/TSV/XML use the full filename.
- **Normalization (ordinary mode):** Cleans heading spacing, trailing spaces (preserving two-space hard breaks), extra blank lines, residual placeholders, broken links, repeated table delimiter rows, and running headers/footers on `>= 4`-page paged docs (edge lines `<= 100` chars appearing on `>= 60%` and `>= 3` pages). Soft-wrapped link labels keep their text. Repeated equations and short labels with multiple changing numbers stay in the body. Output ends with one newline.
- **Pure mode (`--pure`):** Bypasses normalization and preserves existing input YAML/body verbatim. `okf` still writes required OKF frontmatter (`type`, `title`, `description`, `resource`, `tags`, `generated.{by,at}` in UTC `Z`).
- **Profiles & page markers:** `rag`, `obsidian`, and `okf` reshaping rules and the frozen `images.json` schema are documented in [Output Profiles](output-profiles.md). Profiles run after LLM enhancement on both base and `.llm.md`. Standalone `<!-- Page number: N -->` and `<!-- Slide number: N -->` comments are stripped afterwards unless `--page-markers` / `output.page_markers=true` is set (`rag` converts them to `<!-- page: N -->` first).

## Names from URLs

- Uses the percent-decoded last path segment (or host when absent), bounded to `200` chars with unsafe filesystem chars replaced. Secret-looking path segments or query values never enter filenames.
- Appends the first identifying query parameter (`id`, `v`, `p`, `pid`, `tid`, `nid`, `aid`, `vid`, `story`, `article`, `post`, `topic`, `thread`, `item`, `video`, `doc`, `*id`, `*_id`; bare `page` and search/tracking params excluded), e.g. `news_ycombinator_com_item_8863.md`, `youtube_com_watch_abc.md`.
- X/Twitter posts (`x.com`, `twitter.com`, `fxtwitter.com`, `vxtwitter.com`, `fixupx.com`, etc.) name outputs `<user>-status-<id>.md`.

## Files and assets

- Base and enhanced outputs share a conflict namespace (`report.pdf.md`, `report.pdf.llm.md`; `rename` emits `report.pdf.v2.*`; `--dry-run` previews final names without writing).
- Extracted assets use SHA-256 content-prefix filenames under `.markitai/assets/` (or `assets/` in `rag`/`obsidian`). Asset remapping covers inline/reference Markdown links, wikilinks, HTML media attributes, and [CSS resources](html.md#css-resources) while protecting code blocks/comments.
- On Unix, documents/assets/reports use the process umask (commonly `0644`); coordination/ownership/receipt/lock files use owner-only modes (`0600`/`0700`).

## Atomic publication and ownership

To prevent concurrent writers or interrupted retries from clobbering user-edited files, CLI output directories maintain private coordination metadata under `.markitai/ownership/`:

- **Locks & symlink policy:** Locks follow canonical real filesystem paths (`flock` on Unix, `LockFileEx` on Windows; blocked Windows renames retry up to 5× with 50 ms backoff). Empty member lock files under `.markitai/ownership/members/` stay on disk intentionally so concurrent processes share one lock domain. Directory batches skip symlinks by default (`skip_reason: "symlink"`); set `output.allow_symlinks: true` to follow user-owned directory aliases (document leaves remain protected unless explicitly allowed).
- **Grouped publication & durability fences:** Batch items stage temp files + prepared ownership receipts (`F_BARRIERFSYNC` on verified local macOS APFS/HFS, `File::sync_all` elsewhere), install the receipt before renaming the document, and flush volume fences per batch window before reporting success.
- **Recovery decisions on `--resume` / retry:**

| Observed target file | Recovery action |
|---|---|
| Matches prepared receipt identity, length, and SHA-256 | Recognized as native output; owned retry allowed |
| Matches recorded prior authorized object | Retains authorization after pre-rename crash |
| Absent | Recreates via no-clobber publication |
| Modified bytes, foreign file identity, or missing/conflicting receipt | **Preserves existing file and fails implicit retry** (never infers ownership from path or hash alone) |

Platform identity primitives use `(st_dev, st_ino, st_ctime, O_NOFOLLOW)` on Unix and `(volume serial, FILE_ID_INFO, ChangeTime, FILE_FLAG_OPEN_REPARSE_POINT)` on Windows.
