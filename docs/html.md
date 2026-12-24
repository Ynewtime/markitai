---
website: false
---

# Native HTML extraction

Full HTML extraction converts local files and fetched web pages in Rust (`scraper` + `htmd`) without executing scripts or opening a browser. Fragment rendering (used by EPUB, Office, and email) skips page-level article selection and streamed recovery.

## Rendering and URL handling

- **Sanitization & chrome removal:** Strips scripts, styles, hidden elements (`hidden`, `display:none`, `visibility:hidden`, `aria-hidden="true"` except paywall containers, Tailwind `empty:hidden` only when empty, closed `<dialog>`), print-hidden elements (`.noprint`, `data-print-layout="hide"`, `data-block="donotprint"`), page navigation/headers/footers, breadcrumbs, pagination, skip links, modern component/test chrome (`data-component`, `data-testid`/`data-qa`/`data-cy`, `[data-ad-wrapper]` guarding mixed `with-ad` article wrappers, short non-code/non-math `[role="complementary"]`), entry forms, UI toggle checkboxes, share bars, cookie banners, duplicate `<h1>`-adjacent/hero-header metadata blocks, flat-DOM trailing Related/CTA/Author-Bio heading cascades, orphaned leading/trailing horizontal rules, and standalone UI boilerplate leaves while keeping form prose, section footers, and delimiter-less/heading/inline-in-`<p>` IDs safe from accidental substring chrome matches.
- **Structure standardization & resilience:** Restores ARIA semantic roles (`role="paragraph"|"list"|"listitem"|"heading"`), Mintlify/MDX `<span data-as="…">`, and block-styled paragraph `<span>` elements; maps Obsidian, GitHub `.markdown-alert-*`, Bootstrap `.alert-*`, Docusaurus `.theme-admonition`, VitePress `.custom-block`, and MDN `.notecard` boxes into `[!type]` callouts; merges decorative drop-caps (`.dropcap`, `.drop-cap`, `.lettrine`, and `<span data-caps="initial">` + `<small>`) and consecutive Verso (Lean 4) code blocks; preserves embedded `<lite-youtube>` and YouTube/Vimeo/Bilibili `<iframe>` videos as canonical Markdown links; deduplicates consecutive standalone hero/cover images by normalized filename stem (unwrapping `/_next/image?url=...` proxies while distinguishing generic basenames by path) and duplicate leading `## <Title>` headings; and falls back to an adaptive no-chrome retry or JSON-LD `articleBody`/`text` recovery when full-page extraction yields suspiciously few words.
- **Markdown formatting:** `<br>` emits hard line breaks; task lists keep `[x]`/`[ ]`; `<ruby>` renders `漢字(kanji)`; table cells escape `|` and join lines with `<br>`; callouts and safe headings preserve structure without trailing spaces.
- **Examples in table cells** — A language-tagged code block can keep its language, indentation and blank lines in `<pre><code>`. Quotes use `<blockquote>`. These stay inside the cell, with line breaks encoded so they cannot create extra rows.
- **Content relationships** — Grouped table headers, row and column spans, and groups of definition terms can use a limited set of inline or block HTML elements. Complex content that needs the regular media, note or math readers stays on those paths. Revisions, dates, abbreviation expansions, quoted sources and referenced section anchors are preserved when possible. A linked table index can keep its named targets. Padding images in table headers may be removed when the cell has its own label. A Markdown viewer that disables embedded HTML may hide some of this structure.
- **URLs & metadata:** Resolves relative links against the fetched URL (or `<base href>` / canonical link for saved files; local image paths stay relative). Keeps safe `http(s):`, `mailto:`, `tel:` and in-page fragment destinations; `javascript:` links keep visible text only. Extracts `title` (3-tier CJK-aware site-suffix/breadcrumb/versioned-doc stripping and template-placeholder rejection), `author` (meta tags, relaxed JSON-LD `@graph`/`@id`, `citation_author` inversion, and a bounded single-pass pre-pruning DOM fallback guarded against uncredited false positives), strictly separated `published` and `modified` dates (multi-locale ISO/RFC/EN/FR/DE/ES/CJK parser with link-hijack guards on `<time>`), BCP-47 `language`, `site`, `description`, and `canonical_url` into `Document.metadata` (`modified` is ordered after `published` in URL frontmatter).
- **Saved fragments** — If a local HTML fragment has only one top-level `article` or `main` and unwrapped text beside it, the reader can keep that text and issue a warning. Check the fragment boundaries. Full HTML pages and web responses use ordinary article selection.
- **Local pictures:** Local HTML files referencing relative images bind them into the shared asset pipeline (respecting symlink and traversal boundaries) without making network requests.

## Article selection

Before conversion, full pages select one coherent content region:

- Scores visible text/paragraphs once per DOM node (using CJK-aware word counting and a `0.3×` link-density weight for in-page `#hash` anchors) across `main`, `role=main`, `article`, `itemprop=articleBody`, and established classes (`entry-content`, `post-content`, `blog-post-content`). Asides and footnote sections score neutrally.
- Picks a container when it holds `>= 60%` of the surrounding region's score (keeping the wider region if substantial non-menu/non-comment prose sits outside). Multiple sibling articles keep their common container. When no `<main>`/`<article>` exists, a strictly guarded table-layout fallback recovers dominant prose cells in legacy table-layout essays without touching data tables or Hacker News.
- Recognizes GitHub README (`markdown-body` + `entry-content` + `itemprop=text`) and full issue views (`data-testid=issue-viewer-container`), excluding metadata sidebars and comment action controls.
- Generic "Related Posts" removal requires `>= 2` linked cards and no independent prose/tables/quotes in the block.

## Reading sites

Dedicated site readers (`formats/html/sites.rs`) extract clean article markup from known sites before handing off to the generic converter. Saved pages identify their site via `<!-- saved from url=... -->`, canonical link, `og:url`, `<base href>`, or site DOM markers (overridden by a foreign canonical URL); fallback to the generic reader runs if markers are absent or empty.

| Site | Scope | Extraction source |
|---|---|---|
| **Zhihu** (`zhihu.com`, `zhuanlan.zhihu.com`) | Answers, columns, questions | `<script id="js-initialData">` JSON, else `.RichContent-inner` / `.Post-RichText` (lazy `data-original` images, TeX `$…$`) |
| **WeChat** (`mp.weixin.qq.com`) | Articles | `#js_content` (even with `visibility:hidden`), `#activity-name`, `#js_name`, `data-src` images; adds `account` frontmatter |
| **cnblogs** (`cnblogs.com`) | Posts | `#cnblogs_post_body`, `#cb_post_title_url`, `.postDesc`, `#post-date` |
| **Jianshu** (`jianshu.com`) | Notes | `<article>`, `__NEXT_DATA__` author/date, `data-original-src` images |
| **OSCHINA** (`oschina.net`) | Blog posts | `.blog-content .editor`, title/info (strips AI summary, ads, comments) |
| **Bilibili** (`bilibili.com`) | Opus, columns, and videos (`BV…`) | `.opus-module-content` (strips `@` image resize suffix); video pages enrich same-origin WBI-signed view/player/subtitle APIs (with official `view_points` chapters or inline `__INITIAL_STATE__`) into clickable `?t=` transcript timestamps |
| **Douban** (`douban.com`) | Reviews | Review body & metadata (browser-rendered or saved HTML) |
| **GitHub / YouTube / X / BBCode** | Issues, PRs, releases, videos, posts, announcements | Dedicated structured extractors for GitHub issues/PRs/releases, YouTube metadata/chapters/transcripts with clickable timestamps, X articles/posts (capturing direct `video.twimg.com` MP4 links via same-origin CDP GraphQL responses with optional authorized mirror video-link backfill so videos play inline), and BBCode forums |
| **AI Conversations** (`chatgpt.com`, `claude.ai`, `gemini.google.com`, `grok.com` / `x.com/i/grok`) | Shared and saved conversation pages | Turn-by-turn speaker blocks with fenced user prompts, hybrid main conversation + side-panel Deep Research report / Canvas / Artifact sections with normalized headings (`report_count` frontmatter), stripped UI/copy/workflow chrome and Gemini trailing follow-up suggestion cards & lead-in prompts, and numbered `## Sources` citations (ChatGPT/Grok inline citations & Gemini browse sources) |
| **Forums & Publishers** (`reddit.com`, Discourse, `lwn.net`, `medium.com`, Substack, `nytimes.com`, `wikipedia.org`, `leetcode.com`, `wiki.c2.com`) | Threads, topics, articles, problems, wiki entries | Old/Shreddit posts & nested comments (with same-origin `old.reddit.com` and Atom `.rss` fallback), self-hosted Discourse topics/replies, LWN nested `CommentBox` threads, Medium metered articles (preserving zoomable figure images), Substack full articles (rendered DOM & SSR preload JSON, leaving Notes to the Note reader), NYTimes `window.__preloadedData`, Wikipedia `#mw-content-text` (keeping `.infobox` and math, stripping edit/navbox/ambox chrome), LeetCode problem descriptions, and C2 Wiki JSON markup |
| **Social Feeds** (`bsky.app`, Mastodon, `threads.net`/`threads.com`, `linkedin.com`) | Threads, statuses, posts, Pulse articles | Author threads, nested reply trees, quoted posts, full-size media upgrades, Mastodon emoji alt restoration, and LinkedIn commentary/comments |

## Code blocks

Confirmed code blocks emit sanitized `<pre><code>` pairs with safe language classes, ignoring copy buttons, hover popups, and gutter line numbers:

- **Supported highlighters:** Chroma/Pygments/Sphinx (`highlight-<lang>`), Highlight.js (bare `hljs <lang>` classes and `td.hljs-ln-numbers`/`td.hljs-ln-code` line-number tables), Rouge, PrismJS (`div[class*="prismjs"]`), JetBrains Writerside (bare `div.code-block[data-lang]`), CodeMirror, React Syntax Highlighter, Rehype/Shiki, Mintlify, Expressive Code, Hexo `br` rows, Twoslash hover labels, WordPress SyntaxHighlighter, and GitHub embedded file excerpts (`td.blob-code`, strips `td.blob-num` and common indent, normalizes compound scopes like `highlight-text-html-basic` → `html`).
- **Language detection:** Reads `data-language`, `data-lang`, `language`/`lang`, `language-*`/`lang-*`, `highlight-*`, `hljs <lang>`, MDN `brush:` classes, or copy-header labels (never guesses from code tokens). Drops redundant language-label siblings (e.g. MDN `span.language-name`) and leading structural newlines inside `<pre>`/`<code>`.
- **Protection:** Confirmed code blocks are shielded from math, footnote, and prose-cleanup passes; fences scale longer than embedded backtick runs. CSS-only wrapping and virtualized DOM-absent editors are out of scope.

## Math and footnotes

- **Math:** Recovers TeX `<annotation encoding="application/x-tex|x-latex|text/tex">` first (before `data-latex`/`alttext`, rejecting degraded flat attributes when structured MathML is present), translates Presentation MathML (emitting right-side `\tag{...}` for single-row `<mtable><mlabeledtr>`), reconstructs MathJax v3 CHTML (`mjx-*`) when assistive MathML is absent, and escapes `<tag`/`](` sequences inside `$…$` / `$$…$$` outside code blocks.
- **Footnotes:** Detects standard back-linked footnote sections and inline markers, normalizing them into Markdown footnotes (`[^1]` / `[^1]: ...`) without mangling ordinary links.

## HTML regression gates

- **In-repo Tier 1 gates (`crates/markitai-core/tests/`):** Runs all 147 Turndown 7.2.5 cases (133 strict AST matches, 5 lone-subheading input normalizations, 6 intentional improvements, 3 unsupported opt-in `preformattedCode` cases) and 18 `turndown-plugin-gfm` 1.0.2 cases (11 strict AST matches including column-alignment checks, 7 intentional divergences including headerless table rendering and `<th align>` normalization) through `extract_html` (`html_turndown_conformance.rs`), 19 Turndown bench shapes + 7 adversarial linear-time N-vs-2N scaling & output-budget gates (`html_perf_stress.rs`), and an 82-case SHA-256-locked synthetic structural & metadata CI gate with `<512 B` vs `>=512 B` prefilter parity checks (`html_structural_gate.rs`).
- **External real-world benchmarks:** Multi-genre corpora containing third-party web snapshots (WebMainBench, WCXB, Defuddle fixtures, Readability test-pages, ScrapingHub AEB) stay strictly under gitignored `.local/` with pinned revisions and SHA-256 manifests; published cross-tool results and methodology live in [HTML Benchmarks](html-benchmarks.md).

## Streamed HTML

Full HTML pages restore selected React Fizz transport containers (`$RC("B:0","S:0")`, `$RS("S:1","P:1")`) in place without running JavaScript:

- **Explicit instructions:** Top-level `$RC`/`$RS` calls in inline scripts with unique `B:`/`S:`/`P:` hex IDs (1–16 digits), empty target templates, balanced `<!--$?-->`/`<!--/$-->` markers, and non-inert transport sources.
- **Script-stripped snapshot fallback:** Activates when zero executable scripts/boundary markers remain, visible semantic text is `< 120` units, and a single hidden transport segment dominates visible text (`>= 3×` visible) with either semantic article prose (`>= 200` units, `>= 3` paragraphs), structured heading + prose/lists (`>= 150` units), or a semantic `<main>`/`<article>` placeholder ancestor (`>= 150` units), matching exact `B:`/`P:` suffixes first or a unique top-level `B:*` placeholder within 16 hops.
- **Bounds:** `200,000` DOM nodes, `512` transport IDs, `2 MiB` inline script text, `256` instructions, `128` element depth. Over-limit pages keep the original DOM.

## CSS resources

HTML `style` attributes and `<style>` elements (absent, empty, or `text/css` type) are tokenized with `cssparser` so asset relocations follow filtered/renamed assets (no stylesheet evaluation or remote download):

- **Rewritten syntax:** `url()`, static `src()`, `image()`, `@import`, and `image-set()` / `-webkit-image-set()` (numeric `x`/`dppx`/`dpi`/`dpcm` and quoted `type()` descriptors; `calc()`/`min()`/`max()` left unchanged). Max nesting depth `64`.
- **Identity & filtering:** Decodes CSS/percent escapes for lookup, preserves query/fragment, re-encodes replacement paths safely, and looks up each destination once. Filtered URLs become `url("")` (preserving CSS grammar); filtered `image-set()` drops affected candidates. `@namespace` URLs are never relocated; CSS tokens never trigger `image_only` detection.
