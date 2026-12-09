# Final Tokenizer Evaluation and Selection Report

**Project:** Jamshid Tokenizer Laboratory\
**Evaluation script:** `smoketest.py`\
**Evaluation date:** 2026-12-09\
**Evaluated tokenizers:** 12\
**Execution result:** 12 successful, 0 failed\
**Selected tokenizer:** **IBNSina 1.5B (`rustbpe`, vocabulary size
32,768)**

------------------------------------------------------------------------

## 1. Executive Summary

Twelve tokenizer configurations were evaluated using the same
multilingual test corpus. The evaluation covered Persian, English,
Arabic, Turkish, Chinese, Russian, Spanish, French, German, and Hindi.

The selection for this project is **IBNSina 1.5B**. The primary reason
is its Persian tokenization efficiency: it produced the lowest Persian
token count among all evaluated tokenizers (120 tokens), corresponding
to **1.277 tokens per word** and **7.867 UTF-8 bytes per token**. It
also passed the Persian round-trip check in the supplied test output.

This selection is appropriate when Persian is the primary target
language and compact Persian tokenization is the leading objective. It
is not a claim that IBNSina is the best general-purpose multilingual
tokenizer. Its results for several other languages are substantially
weaker, particularly Chinese, Russian, and Hindi.

All 12 test programs completed successfully. This means the test harness
ran to completion for every listed configuration; it does **not** mean
every tokenizer achieved perfect round-trip fidelity or comparable
multilingual quality. XLM-RoBERTa, for example, had Persian and Chinese
round-trip mismatches.

### Key decision metrics for Persian

  Metric                           IBNSina 1.5B result
  ------------------------------ ---------------------
  Total tokens                                 **120**
  Total words                                       94
  Tokens per word                            **1.277**
  Tokens per character                     **0.23346**
  UTF-8 bytes                                      944
  Bytes per token                            **7.867**
  Tokens per 1,000 UTF-8 bytes             **127.119**
  Round trip                                  **PASS**

The lower token count and higher bytes-per-token value indicate more
compact encoding for this particular Persian test corpus. These results
should be validated on a larger, representative Persian dataset before
being treated as a universal performance guarantee.

------------------------------------------------------------------------

## 2. Evaluation Scope and Methodology

### 2.1 Languages

The test corpus included ten languages:

1.  Persian
2.  English
3.  Arabic
4.  Turkish
5.  Chinese
6.  Russian
7.  Spanish
8.  French
9.  German
10. Hindi

The supplied output reports the following corpus word counts:

  Language     Words   UTF-8 bytes
  ---------- ------- -------------
  Persian         94           944
  English         83           563
  Arabic          74           862
  Turkish         75           648
  Chinese         10           531
  Russian         70         1,118
  Spanish        105           690
  French          96           725
  German          87           669
  Hindi          110         1,559

The Chinese word count is based on the test program's reported
segmentation and should not be directly compared with
whitespace-delimited word counts in languages such as English or
Persian.

### 2.2 Metrics

The evaluation reported the following metrics:

-   **Total Tokens:** Number of tokens generated for the test text.
-   **Tokens per Word:** Total tokens divided by the reported word
    count. Lower is generally better for compactness, but word
    segmentation conventions differ by language.
-   **Tokens per Character:** Token count divided by character count.
    Lower generally indicates fewer tokens for the same text.
-   **Average Tokens per Sentence:** Average token count per sentence.
-   **UTF-8 Bytes:** Byte length of the original input text.
-   **Bytes per Token:** UTF-8 input bytes divided by token count.
    Higher generally indicates more compact tokenization.
-   **Tokens per 1,000 Bytes:** Number of tokens generated per 1,000
    input bytes. Lower generally indicates more compact tokenization.
-   **Round Trip:** Whether decoding the encoded token sequence
    reproduces the original input exactly.

### 2.3 Important interpretation note

Token count and byte efficiency are related but not interchangeable. For
a fixed input, fewer tokens means a higher bytes-per-token value and a
lower tokens-per-1,000-bytes value.

Round-trip correctness is a separate requirement. A tokenizer can
produce a compact token sequence while still failing to reproduce the
original text exactly. Exact round-trip behavior is especially important
for scripts and languages where invisible or easily normalized
characters carry meaning or formatting information.

------------------------------------------------------------------------

## 3. Tokenizers Evaluated

The following 12 tokenizer configurations were tested:

    \# Tokenizer
  ---- ---------------------------
     1 deepseek-v4.1-flash-1017
     2 devstral-small-2505
     3 gemma-3-4b-it
     4 gpt-4o (`o200k_base`)
     5 ibnsina-1.5b
     6 kimi-k3.1-pro
     7 lfm3-1.7b
     8 mistral-7b-v0.3
     9 muse-spark-open-816b-a42b
    10 phi-3-mini-4k-instruct
    11 qwen3-0.6b
    12 xlm-roberta-base

IBNSina loaded successfully as a `tiktoken.core.Encoding` instance. Its
tokenizer name was reported as `rustbpe`, with a vocabulary size of
32,768.

------------------------------------------------------------------------

## 4. Comparative Token Count Results

The following table consolidates the total token counts reported by the
test program. Lower counts indicate more compact tokenization for the
exact test sample.

  --------------------------------------------------------------------------------------------------------------------------
  Tokenizer                     Persian   English   Arabic   Turkish   Chinese   Russian   Spanish   French   German   Hindi
  --------------------------- --------- --------- -------- --------- --------- --------- --------- -------- -------- -------
  deepseek-v4.1-flash-1017          202        96      164       251        84       158       150      154      158     341

  devstral-small-2505               156        99      124       193       155       158       134      130      139     224

  gemma-3-4b-it                     147        95      148       162        99       128       126      128      126     145

  gpt-4o                            158        95      136       169       111       135       129      127      125     175

  **ibnsina-1.5b**              **120**       104      313       335       410       673       253      246      283     973

  kimi-k3.1-pro                     248        96      232       240        82       226       183      183      193     324

  lfm3-1.7b                         230        98      124       198       108       180       145      137      141     309

  mistral-7b-v0.3                   507       103      412       295       186       219       187      187      196     625

  muse-spark-open-816b-a42b         156        96      168       156        99       115       128      128      123     190

  phi-3-mini-4k-instruct            522       106      422       282       231       189       176      179      176     651

  qwen3-0.6b                        304        97      179       193        96       181       158      160      168     557

  xlm-roberta-base                  123       110      138       139       107       128       135      140      136     154
  --------------------------------------------------------------------------------------------------------------------------

### 4.1 Persian comparison

    Rank Tokenizer                  Persian tokens   Tokens per word
  ------ ------------------------ ---------------- -----------------
       1 **IBNSina 1.5B**                  **120**         **1.277**
       2 XLM-RoBERTa                           123             1.309
       3 Gemma 3 4B IT                         147             1.564
       4 Devstral Small 2505                   156             1.660
       4 Muse Spark Open                       156             1.660
       6 GPT-4o                                158             1.681
       7 DeepSeek V4.1 Flash                   202             2.149
       8 LFM3 1.7B                             230             2.447
       9 Kimi K3.1 Pro                         248             2.638
      10 Qwen3 0.6B                            304             3.234
      11 Mistral 7B v0.3                       507             5.394
      12 Phi-3 Mini 4K Instruct                522             5.553

IBNSina generated 3 fewer Persian tokens than XLM-RoBERTa on this
sample, approximately a **2.44% reduction** relative to XLM-RoBERTa's
token count. Compared with Gemma 3 4B IT, IBNSina generated
approximately **18.37% fewer tokens**.

These percentages describe only the supplied test corpus. They should
not be interpreted as guaranteed savings across all Persian text.

------------------------------------------------------------------------

## 5. Detailed IBNSina Results

IBNSina's reported results are summarized below.

  ----------------------------------------------------------------------------------------------------
  Language      Tokens     Words   Tokens/Word   Tokens/Character   Bytes/Token   Tokens/1,000 Round
                                                                                         Bytes Trip
  ---------- --------- --------- ------------- ------------------ ------------- -------------- -------
  Persian          120        94     **1.277**            0.23346     **7.867**    **127.119** PASS

  English          104        83         1.253            0.18472         5.413        184.725 PASS

  Arabic           313        74         4.230            0.66880         2.754        363.109 PASS

  Turkish          335        75         4.467            0.56780         1.934        516.975 PASS

  Chinese          410        10        41.000            2.31638         1.295        772.128 PASS

  Russian          673        70         9.614            1.13300         1.661        601.968 PASS

  Spanish          253       105         2.410            0.37097         2.727        366.667 PASS

  French           246        96         2.562            0.34746         2.947        339.310 PASS

  German           283        87         3.253            0.42944         2.364        423.019 PASS

  Hindi            973       110         8.845            1.65758         1.602        624.118 PASS
  ----------------------------------------------------------------------------------------------------

### 5.1 Persian

Persian is IBNSina's strongest result in this evaluation. It achieved
the lowest token count among the 12 tested configurations and a high
bytes-per-token ratio.

This is the main quantitative reason for selecting it for a
Persian-focused tokenizer project.

### 5.2 English

The English result is reasonable but not the best in the comparison.
Gemma 3 and GPT-4o each generated 95 tokens, while IBNSina generated
104.

This difference is acceptable if Persian performance is the primary
objective, but it should be considered if English becomes a major target
language.

### 5.3 Arabic and Turkish

IBNSina generated 313 Arabic tokens and 335 Turkish tokens. These counts
are considerably higher than the results from several competing
tokenizers.

The current evidence therefore does not support selecting IBNSina as a
general-purpose Arabic or Turkish tokenizer.

### 5.4 Chinese, Russian, and Hindi

These are the clearest weaknesses in IBNSina's current multilingual
results:

-   Chinese: 410 tokens
-   Russian: 673 tokens
-   Hindi: 973 tokens

These values are substantially higher than those of the other tested
configurations. The Hindi result is particularly inefficient relative to
the comparison set.

If broad multilingual support becomes a product requirement, these
languages need dedicated optimization and a new evaluation cycle.

### 5.5 Spanish, French, and German

IBNSina also produces higher token counts for these languages than most
of the competing tokenizers. Its current strengths are therefore
concentrated in Persian rather than distributed evenly across the tested
languages.

------------------------------------------------------------------------

## 6. Round-Trip Correctness

Round-trip correctness checks whether the original text can be
reconstructed after encoding and decoding.

### 6.1 IBNSina

The supplied output reports `Round Trip: PASS` for all ten languages.

This is an important positive result. In particular, Persian text
containing zero-width non-joiner characters (ZWNJ) was reported as
successfully reconstructed by IBNSina.

### 6.2 XLM-RoBERTa

XLM-RoBERTa produced the following reported mismatches:

-   Seven Persian samples lost the ZWNJ character (`U+200C`), replacing
    it with an ordinary space.
-   One Chinese sample changed a full-width Chinese comma (`，`) to an
    ASCII comma (`,`).

Its reported round-trip accuracy was:

  Language           Result
  ---------- --------------
  Persian        3/10 (30%)
  English      10/10 (100%)
  Arabic       10/10 (100%)
  Turkish      10/10 (100%)
  Chinese        9/10 (90%)
  Russian      10/10 (100%)
  Spanish      10/10 (100%)
  French       10/10 (100%)
  German       10/10 (100%)
  Hindi        10/10 (100%)

The Persian mismatch is significant because ZWNJ is an important
orthographic character in Persian. Replacing it with an ordinary space
can change the original text's formatting and orthographic
representation.

### 6.3 Round-trip conclusion

For a Persian tokenizer, exact preservation of ZWNJ and other Unicode
characters should be treated as a core correctness requirement, not
merely a cosmetic improvement.

IBNSina passed the supplied round-trip tests. Further tests should cover
Persian half-spaces, Arabic and Persian character variants, diacritics,
punctuation, emoji, mixed right-to-left and left-to-right text, and
normalization-sensitive Unicode sequences.

------------------------------------------------------------------------

## 7. Comparison with GPT-4o and Other Strong Baselines

GPT-4o, using `o200k_base`, provides a useful reference point.

  Language     GPT-4o tokens   IBNSina tokens Lower token count
  ---------- --------------- ---------------- -------------------
  Persian                158          **120** IBNSina
  English             **95**              104 GPT-4o
  Arabic             **136**              313 GPT-4o
  Turkish            **169**              335 GPT-4o
  Chinese            **111**              410 GPT-4o
  Russian            **135**              673 GPT-4o
  Spanish            **129**              253 GPT-4o
  French             **127**              246 GPT-4o
  German             **125**              283 GPT-4o
  Hindi              **175**              973 GPT-4o

IBNSina wins clearly on Persian token count in this sample, while GPT-4o
is substantially more compact on the other nine languages.

This comparison reinforces the intended positioning: **IBNSina is
selected as a Persian-first tokenizer, not as a multilingual replacement
for GPT-4o's tokenizer.**

------------------------------------------------------------------------

## 8. Execution Environment and Warnings

The test output included several Transformers and PyTorch warnings.

### 8.1 PyTorch version warning

Several tests printed:

`Disabling PyTorch because PyTorch >= 2.6 is required but found 2.5.1+cu121`

The environment also reported that PyTorch was unavailable to
Transformers and that only tokenizer, configuration, and file/data
utilities could be used.

**Interpretation:** The tokenizer tests completed, but the environment
did not provide a compatible PyTorch installation for model execution.
Since this evaluation focuses on tokenizer loading, encoding, decoding,
and token counts, this warning does not by itself invalidate the
tokenizer measurements.

However, these results do not demonstrate that the associated language
models can be loaded or run successfully in this environment.

### 8.2 DeepSeek configuration warning

The DeepSeek test printed a warning about a model configuration type
mismatch (`deepseek_v41` versus an empty model type).

The tokenizer evaluation still completed. This warning should be
investigated separately if the associated model is later used for
inference.

### 8.3 Transformers deprecation warning

The Kimi test printed a `FutureWarning` indicating that `rope_scaling`
is deprecated in favor of `rope_parameters`.

This is a model-configuration maintenance warning rather than a
tokenizer quality result.

### 8.4 Environment conclusion

The current test environment is sufficient for the reported tokenizer
comparison, but it should not be treated as a validated inference
environment. Model execution and tokenizer evaluation should remain
separate test objectives.

------------------------------------------------------------------------

## 9. Final Selection Rationale

**Selected tokenizer: IBNSina 1.5B**

The decision is based on the following evidence:

1.  **Best Persian token count:** IBNSina generated 120 tokens, the
    lowest result among all 12 configurations.
2.  **Strong Persian compactness:** It achieved 1.277 tokens per word
    and 7.867 bytes per token.
3.  **Persian round-trip success:** The supplied test reports exact
    round-trip success for Persian.
4.  **Unicode preservation in the tested samples:** Unlike the reported
    XLM-RoBERTa Persian mismatches, IBNSina passed the provided Persian
    round-trip checks, including the tested text containing ZWNJ.
5.  **Successful tokenizer loading:** IBNSina loaded as a `rustbpe`
    encoding with a vocabulary size of 32,768.
6.  **Successful test execution:** Its test completed without a reported
    failure.

### Trade-offs accepted

The selection comes with known limitations:

-   English tokenization is not the best in the comparison.
-   Arabic and Turkish token counts are relatively high.
-   Chinese, Russian, and Hindi tokenization is substantially less
    efficient.
-   The current corpus is small and cannot establish performance across
    all domains, writing styles, or vocabulary distributions.

These limitations are acceptable only under the project's current
Persian-first objective. If the product requirements change to balanced
multilingual support, the tokenizer should be reevaluated rather than
assuming this selection remains optimal.

------------------------------------------------------------------------

## 10. Recommendations Before Production

The following work is recommended before treating the tokenizer as
production-ready.

### 10.1 Expand the Persian evaluation corpus

Test a larger collection of Persian text from:

-   News and formal writing
-   Books and long-form prose
-   Conversational and informal text
-   Social media
-   Technical and scientific documents
-   Code mixed with Persian
-   Persian text containing numbers, dates, URLs, and Latin words

Report both aggregate results and per-domain results.

### 10.2 Add Unicode and normalization tests

Include explicit tests for:

-   ZWNJ (`U+200C`)
-   Zero-width space (`U+200B`)
-   Right-to-left mark and left-to-right mark
-   Arabic Yeh versus Persian Yeh
-   Arabic Kaf versus Persian Keheh
-   Combining marks and diacritics
-   Arabic and Persian punctuation
-   Full-width and ASCII punctuation
-   Emoji and multi-code-point emoji sequences
-   Mixed Persian-English text

The default correctness target should be exact input reconstruction
unless a documented normalization policy explicitly defines otherwise.

### 10.3 Measure operational performance

The current report does not include throughput or memory measurements.
Add benchmarks for:

-   Encoding throughput (characters or bytes per second)
-   Decoding throughput
-   Batch encoding performance
-   Peak memory usage
-   Initialization and loading time
-   Performance on short and long documents

### 10.4 Validate vocabulary and token distribution

Analyze:

-   Most frequent tokens
-   Most frequent unknown or fragmented character patterns, if
    applicable
-   Average token length
-   Token frequency distribution
-   Coverage of common Persian morphemes and affixes
-   Fragmentation of names, technical terms, and borrowed words

### 10.5 Establish regression tests

Keep a fixed Persian test suite and run it whenever the tokenizer
vocabulary, training data, pre-tokenization rules, or encoding
implementation changes.

At minimum, track:

-   Persian token count
-   Tokens per word
-   Bytes per token
-   Exact round-trip accuracy
-   ZWNJ preservation
-   Encoding and decoding speed

A new tokenizer version should not be accepted solely because its
aggregate token count decreases. Correctness must remain intact.

------------------------------------------------------------------------

## 11. Final Verdict

The evaluation supports selecting **IBNSina 1.5B (`rustbpe`, vocabulary
size 32,768)** as the tokenizer for the current Persian-focused project.

It achieved the lowest Persian token count among the 12 evaluated
configurations, strong Persian byte efficiency, and a passing round-trip
result. These are the most relevant measured outcomes for the project's
stated selection objective.

At the same time, the multilingual results show that IBNSina is not yet
competitive as a general-purpose tokenizer across all ten tested
languages. Its use should therefore be documented as a deliberate
Persian-first design decision.

**Final decision: SELECTED --- IBNSina 1.5B**

**Selection scope:** Persian-first tokenizer.

**Validation status:** Passed the supplied tokenizer smoke tests and
round-trip checks. Broader corpus validation, performance benchmarking,
and production integration testing are still recommended.

------------------------------------------------------------------------

## Appendix A --- Test Execution Summary

    \# Tokenizer                   Execution status
  ---- --------------------------- ------------------
     1 deepseek-v4.1-flash-1017    SUCCESS
     2 devstral-small-2505         SUCCESS
     3 gemma-3-4b-it               SUCCESS
     4 gpt-4o                      SUCCESS
     5 ibnsina-1.5b                SUCCESS
     6 kimi-k3.1-pro               SUCCESS
     7 lfm3-1.7b                   SUCCESS
     8 mistral-7b-v0.3             SUCCESS
     9 muse-spark-open-816b-a42b   SUCCESS
    10 phi-3-mini-4k-instruct      SUCCESS
    11 qwen3-0.6b                  SUCCESS
    12 xlm-roberta-base            SUCCESS
       **Total**                   **12**
       **Successful**              **12**
       **Failed**                  **0**

## Appendix B --- IBNSina Configuration

  Property                     Value
  ---------------------------- ----------------------------
  Test identifier              `ibnsina-1.5b`
  Reported tokenizer type      `tiktoken.core.Encoding`
  Tokenizer name               `rustbpe`
  Vocabulary size              `32,768`
  Loading status               Successful
  Reported round-trip status   PASS for all ten languages

## Appendix C --- Scope and Limitations of This Report

This report is based on the console output supplied from one execution
of `smoketest.py`. It does not independently inspect the test corpus,
tokenizer training data, vocabulary files, pre-tokenization
implementation, or source code.

Consequently:

-   The reported token counts are valid as observations from this run,
    not universal benchmarks.
-   The results do not establish model quality or language
    understanding.
-   The successful test status does not imply that every model can be
    loaded for inference.
-   No statistical confidence intervals or repeated-run variability
    measurements are available.
-   No throughput, latency, or memory comparison was included.
-   The selection recommendation assumes Persian is the primary
    optimization target.

A larger and more representative evaluation should be completed before
making broad claims about production performance.

---

*Created with AI*