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
`chunk_size=200` and `overlap=40`.

When you run `python main.py`, it prompts once for the chunk size and overlap.
Enter a whole number or type `d` at either prompt to use that setting's
default. The overlap must be smaller than the selected chunk size. Calling
`chunk_document()` directly without these arguments uses the same defaults.

After chunking, `main.py` sends the chunks to the configured Sentence
Transformer and prints the embedding matrix shape plus the first five values
of each vector. The model may download its weights the first time it runs.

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
