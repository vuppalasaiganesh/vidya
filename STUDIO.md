# Vidya Studio

Development source awaiting testing. Start with [chat setup](CHAT.md) and a
trained Vidya instruction bundle. The recorded TinyStories pilot is a story
model and has not demonstrated research or report-writing ability.

Open **Studio** in the chat header. **Make document** under a reply copies its
text to the editor. A draft stays in this tab until replaced or reloaded.
Download important work before leaving. The server creates downloads in memory.

## Live view

Configure the local [vision and speech companions](MEDIA.md). Select camera or
share a specific window or screen using the browser permission picker. Only
share content you want analyzed. The browser sends a JPEG up to 1,024 pixels
on its longest side to the local vision endpoint. The previous observation
is included as a short text hint. The next sample starts five seconds after
the last answer completes. Disable repeat to use Ask now manually.

Ask by voice records a question for up to 20 seconds and sends it to the
local speech model. After transcription the browser captures the next frame.
Only the question uses the microphone. Screen audio is excluded. Add observation
to draft copies text only. Stop capture, switching tabs within Studio, closing
Studio or leaving the page stops capture. An in-flight request may still
finish on the host. This is sampled live viewing and can miss brief events.
There is no continuous video model or automatic desktop control.

## Deep research

Install requirements-extras.txt and launch chat.py with --web. Each nonempty
line is a public search query, up to three. The search provider receives those
queries. The server tries up to eight public page reads and retains up to five
distinct readable pages. It prioritizes domain diversity and the existing
source heuristics. Unreadable pages are excluded. No document library, chat
history, live capture or editor draft is sent to the search provider.

Vidya ranks excerpts by term overlap, fits them into the model context and
drafts a report with numbered references. The evidence panel shows the actual
excerpts and checks marker ranges, domain diversity and some numerical claims.
These checks do not verify factual support. Check original links before relying
on a report. The audit refers to the original draft and does not update after
manual edits. Stop requests cancellation between network calls or model tokens.

## Write and export

Install the optional dependencies on the future host.

```sh
python -m pip install -r requirements-documents.txt
```

Enter a brief, generate a draft, edit the text and choose Download. You can
also paste text and download without generating. Use ## headings and - bullets.
Markdown requires no export dependencies. Word and PDF render headings and
lists. PDF uses standard fonts with limited script coverage. PowerPoint uses
headings as slide boundaries and splits long sections. Review wrapping before
presenting. Excel accepts pipe-separated rows with a header and optional
Markdown divider. Cells are literal text to avoid running generated formulas.
Choose Excel before generation to request a table.

POST /studio/run takes mode draft or research, prompt and optional format.
The response streams newline-delimited JSON with a run ID for /cancel.
POST /studio/export accepts title, text and format (docx, pdf, pptx, xlsx or md).

## Deferred checks

Run python -m unittest -v test_studio after installing optional dependencies.
Later check permission denial, microphone release, capture stop, cancellation,
source quality, output formatting and each downloaded file on the new laptop.
No media capture, network research or rendering is required to install the code.
