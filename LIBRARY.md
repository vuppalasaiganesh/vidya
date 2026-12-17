# Personal memory, document retrieval and local tools

Development source awaiting tests. Follow the [chat setup](CHAT.md) with a
trained instruction-tuned bundle. Python's SQLite build must include FTS5.
The default library lives in ~/.local/share/vidya/vidya.sqlite3. To keep it
on a private external drive, choose an existing mounted volume and run

```sh
python chat.py /path/to/vidya-int4 --storage /Volumes/MySSD/vidya-private
```

The storage directory must be outside this checkout. The application creates
the database when the server starts. Library contents are plain SQLite data,
including your original document text and a searchable index. Use a protected
volume and avoid sensitive secrets. Other processes on the computer can use
this unauthenticated loopback service. Keep it off shared networks.

## Remember a preference

Open Library, enter a title and note, then choose Save memory. Alternatively
select Save note under a message, review the proposed text and save it.
Notes can contain up to 500 characters. Edit a note under the same title to
replace it. A new title creates a separate note. New chat resets the transcript
and keeps the library. The model cannot write or delete memories on its own.

With Memory enabled, up to three relevant notes are considered for each turn.
Remaining slots use recently created notes so standing preferences can apply
even without keyword overlap. Disable Memory to exclude saved notes from new
retrieval. Existing turns may repeat old details. Start a new conversation to
remove those turns from context. Remove deletes an item and its passages from
the active database. This does not securely erase disk remnants or backups.

## Ask about a document

Import a text PDF or UTF-8 .txt, .md or .markdown file in Library. The browser accepts up
to 4 MB and the server accepts up to one million characters per document.
Importing the same filename again replaces its text and index after browser
confirmation. Documents are copied once. Changes to the original require
another import.

With Documents enabled, Vidya searches the latest question using SQLite
FTS5 and BM25. Each passage covers up to 720 characters with 120 characters
of overlap. Up to four matches compete for the prompt budget. This is lexical
RAG. Try exact topic terms for better matches. Optional [hybrid search](DEVICES.md) uses Vidya embeddings locally without an
external service. PDF citations include page numbers. The system reserves up to 128 tokens for the
answer and omits references that do not fit. Short pilot contexts may fit
very little evidence. Expand Context supplied to inspect the actual excerpts.
The generated response can still misquote or ignore them. Verify important
claims against the original file.

## Call a tool

| Chat command | Action |
|---|---|
| /calc (45 + 15) * 2 | Bounded arithmetic using +, -, *, /, % and parentheses |
| /time | Server clock with local UTC offset |
| /search solstice agenda | Search imported documents when Documents is enabled |

Explicit commands bypass automatic selection and supply only the requested
result to the existing conversation. Auto tools defaults to off. Enabling it
asks the model to select at most one call from the latest user message in a
separate greedy generation. Retrieved text and earlier turns are excluded
from this decision. A valid call looks like
`{"name":"calc","argument":"12*7"}`. Invalid calls are discarded.
The server executes only the three built-ins and supplies results to the
answer generator. There is no shell, arbitrary file access, network action
or memory mutation in the tool registry. Tool selection quality depends on
training. Use explicit commands when automatic selection is unreliable.

## Programmatic access

The optional Vidya extension on POST /v1/chat/completions is
`"vidya":{"memory":true,"documents":true,"tools":false}`.
For multi-step actions and public web commands see [optional workflows](EXTRAS.md). All three flags default to false for API clients. The browser enables
memory and documents initially. Explicit /calc and /time remain available
with automatic selection off. Evidence appears as vidya_sources in a JSON
response or a stream chunk. OpenAI function calling, embeddings and an MCP server are described in [integrations](INTEGRATIONS.md).

GET /library returns IDs, titles, kinds, sizes and note contents.
POST /library/save accepts JSON fields kind (memory or document), title and
text. It replaces an existing entry with the same kind and title.
POST /library/delete takes a numeric id. These routes are user controls,
separate from model-selected tools.

## Deferred verification

On the future machine run `python -m unittest -v test_library` after installing
the engine dependencies. Then check persistence across restarts, removal,
toggle isolation, source excerpts, short-context behavior and all three
commands with a pilot bundle. The unit checks use a scripted selector and
cannot establish a trained model's tool-selection accuracy.
