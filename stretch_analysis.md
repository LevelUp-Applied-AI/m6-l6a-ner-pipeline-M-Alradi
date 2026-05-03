# EntityRuler Before vs After NER

## Label Distribution (Highlights)

- New labels appear only when the ruler is **before NER**:
  - POLICY: 0 → 6 → 0
  - REPORT: 0 → 2 → 0
  - THRESHOLD: 0 → 19 → 0

- Some existing labels are affected:
  - QUANTITY drops from 92 → 77 (before), then returns to 92 (after)
  - EVENT slightly drops (8 → 2 → 8)

---

## Evaluation Results

Gold labels:

['DATE', 'EVENT', 'GPE', 'LAW', 'LOC', 'MONEY', 'ORG', 'PERSON', 'QUANTITY', 'WORK_OF_ART']


| Model    | Precision | Recall | F1 |
|----------|----------|--------|----|
| Baseline | 0.049    | 0.647  | 0.091 |
| Before   | 0.050    | 0.647  | 0.094 |
| After    | 0.049    | 0.647  | 0.091 |

---

##  Key Observations

- The `EntityRuler` **before NER** successfully adds custom labels:
  - POLICY
  - REPORT
  - THRESHOLD

- The ruler **after NER** has no effect because the model overwrites its entities.

- There is **no real improvement in F1 score**.

---

##  Important Note

The custom labels are **not part of the gold dataset**, so they are ignored during evaluation.

Also, placing the ruler before NER can **override existing entities**, which explains the drop in QUANTITY.

---

## Conclusion

- Use `EntityRuler(before="ner")` for adding domain-specific entities
- It improves coverage, but **not evaluation metrics**
- Be careful with overriding existing entities
