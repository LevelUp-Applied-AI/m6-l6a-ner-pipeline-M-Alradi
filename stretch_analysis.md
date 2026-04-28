# Stretch Analysis — Custom NER with EntityRuler

## Approach

The base `en_core_web_sm` model handles general named entities well (ORG, GPE, DATE, PERSON)
but has no awareness of climate-domain vocabulary. We extended it with an `EntityRuler`
containing **20 patterns** across four custom labels:

| Label          | Examples                                              |
|----------------|-------------------------------------------------------|
| `CLIMATE_EVENT`| El Niño, La Niña, heat dome, flash drought            |
| `POLICY`       | Paris Agreement, Kyoto Protocol, COP28, COP30         |
| `REPORT`       | Sixth Assessment Report, IPCC report, Emissions Gap   |
| `THRESHOLD`    | 1.5°C, 2°C, 450 ppm                                  |

## Improvements

- **Coverage**: The ruler-before pipeline captures every instance of `COP28`, `Paris Agreement`,
  `1.5°C`, and similar terms that the base model either misses entirely or mislabels as
  `CARDINAL` or `WORK_OF_ART`.
- **Consistency**: Rule-based patterns are exact and reproducible; the model produces
  different spans depending on surrounding context.
- **Recall** on standard labels (ORG, GPE, DATE) is unchanged — the ruler adds new labels
  without disrupting existing model predictions (in `after_ner` mode).

## Errors & Limitations

- **False positives in fixed phrases**: Token patterns like `[LIKE_NUM, "°C"]` can fire
  on degree measurements that are not policy thresholds (e.g., "room temperature of 20°C").
- **Partial matches**: `COP [DIGIT]` correctly catches "COP28" but misses "COP Twenty-Eight"
  written out as words.
- **No context sensitivity**: The rule fires whenever the surface form matches, even if
  the sentence is negating or hypothesizing ("not the Paris Agreement's goal").
- **Overlapping spans**: When `ruler` runs `before_ner`, a phrase like
  "IPCC Sixth Assessment Report" may be claimed by two patterns; spaCy keeps the first
  match and drops the other.

## Real Examples

```
text_id=1  THRESHOLD  '1.5 degrees Celsius'
text_id=2  POLICY     'COP28'
text_id=2  POLICY     'Paris Agreement'  (would have been missed as plain text)
text_id=1  REPORT     'Sixth Assessment Report'
```

## Key Takeaway

A hybrid approach — statistical model for general entities + deterministic rules for
domain terms — achieves broader coverage than either alone. The `before_ner` position
is preferable for this corpus because climate terms are the primary focus; if the corpus
mixed many general-news texts the `after_ner` position would reduce noise.
