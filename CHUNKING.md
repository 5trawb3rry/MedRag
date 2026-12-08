# Text Chunking

The `chunk_document()` function in `src/chunking/text_chunking.py` splits a
document's text into smaller, overlapping chunks measured in words. Chunking
makes long documents easier to store and retrieve in a RAG pipeline.

## Input and output

The function accepts a document dictionary containing a string `content` field:

```python
{
    "document_id": "policy-1",
    "filename": "policy.txt",
    "content": "Claims must be reviewed before submission.",
    "metadata": {"file_type": "txt", "source": "policy.txt"},
}
```

It returns a list of chunk dictionaries. Each chunk preserves the original
document fields, replaces `content` with that chunk's text, and adds a unique
`chunk_id`.

## Chunk size and overlap

`chunk_size` is the maximum number of whitespace-separated words in a chunk.
`overlap` is the number of words shared by adjacent chunks. The defaults are
`chunk_size=400` and `overlap=80`.

When you run `python main.py`, it uses those defaults to index the sample text,
PDFs in `data/processed`, and the selected CSV tables in `data/raw`. Calling
`chunk_document()` or creating a `RAGPipeline` without explicit chunk settings
uses the same defaults.

The terminal shows an estimated chunk count before indexing. A progress bar and
estimated time remaining update after each indexing batch; the estimate is
based on the indexing speed observed so far, so it becomes more useful as
processing continues.

The default Sentence Transformer is saved under `models/all-MiniLM-L6-v2` the
first time it is loaded. Later runs load the local copy instead of downloading
the model again. The `models/` directory is ignored by Git.

The indexed chunks and embeddings are also cached locally under
`models/rag_index`. The cache fingerprint includes the source documents, chunk
settings, and embedding model name. If any of these change, the application
builds a new index; matching data reuses the saved embeddings on later runs.

Retrieved context sent to the language model includes each source filename and,
for CSV records, its row number. The prompt asks the model to cite the supplied
`[Context N]` labels in its answer.

For example, with a chunk size of 3 and an overlap of 1:

```text
Input:  one two three four five
Chunk 1: one two three
Chunk 2: three four five
```

The next chunk starts at `chunk_size - overlap` words after the previous
chunk's start. The final chunk can be shorter than `chunk_size`.

## Validation and edge cases

- `chunk_size` must be a positive integer.
- `overlap` must be a non-negative integer smaller than `chunk_size`.
- Invalid types raise `TypeError`; out-of-range values raise `ValueError`.
- Empty or whitespace-only content returns an empty list.
- Words are separated using Python's whitespace splitting, so punctuation stays
  attached to words. Whitespace between words is normalized to single spaces in
  the returned chunks.
