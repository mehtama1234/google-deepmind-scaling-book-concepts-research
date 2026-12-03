# Why does reading a long prompt feel fast while writing one word feels slow? — Clean Companion Writeup

> **Domain:** `google-deepmind-scaling-book-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can a model read a thousand-word prompt in a blink yet spend much longer per word while writing its reply?

While reading a prompt, the reader scans every word on the page in one pass after pulling the book off the shelf once. While writing a reply, the reader makes full trips back to the shelf and reloads old notes just to write one word. When old notes are compressed tightly, however, each trip carries far fewer bytes and writing speeds up.

## 2. 5-Rung Why-Ladder
1. **What changed:** Compress per-token KV cache via Grouped-Query Attention (GQA) or Multi-head Latent Attention (MLA) and batch decode steps up to the HBM capacity ceiling.
2. **Why it helps:** Shrinking KV bytes per token directly cuts HBM reads on every decode step and frees HBM space for larger decode batches that amortize weight fetches across more sequences.
3. **Why that matters:** It relieves the HBM bandwidth and capacity movement wall that throttles autoregressive token generation.
4. **Simple picture:** Reading an entire chapter from one open book is fast, but walking across a library to pull every reference volume off the shelves just to write each single word takes forever.
5. **What would disprove it:** If doubling decode batch size from 16 to 32 at 32K context length fails to increase attention throughput while weight memory bandwidth is not saturated, then per-sequence KV cache reads are not capping decode attention intensity.

## 3. Analogy & Where It Breaks
- **Familiar example:** A librarian checks out a whole stack of books in one cart trip for a class, then makes separate trips across the building for each individual student's private notebook.
- **Where it breaks:** Shared MLP weights benefit from batching across students, whereas each sequence's private KV cache cannot be shared across unrelated prompts except for common system prefixes.

## 4. Active-Recall Transfer Check
- **Scenario:** A tax office processes 500 identical standard forms in one automated batch, then answers individual phone callers whose custom case files must each be fetched from a vault before every single sentence.
- **Question:** *Predict why putting 50 phone agents on the same vault door does not raise work per vault trip, and identify what shrinks vault traffic.*
- **Strong answer:** Explains that each caller has a unique case file so adding callers scales vault reads proportionally to work, and proposes summarizing each case file into a compact cheat sheet before the call.
- **Common misconception:** Assumes handling 50 callers at once amortizes vault trips the same way batching identical standard forms does.
