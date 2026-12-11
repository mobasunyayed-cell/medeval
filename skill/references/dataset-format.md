# Dataset format

One JSON object per line. Lines starting with `#` are comments.

```json
{"id": "anat-001", "question": "Which nerve ...?", "options": {"A": "Ulnar", "B": "Median", "C": "Radial", "D": "Axillary"}, "answer": "C", "specialty": "anatomy", "difficulty": "easy"}
```

- `id` must be unique. Option keys are single capital Latin letters (A to E); `answer` must be
  one of them. `specialty` and `difficulty` are optional and drive the per-group tables.
- Arabic questions are supported: write the text in Arabic and keep the option keys A to E.
  Model answers such as "الإجابة: ب" are mapped to B.
- Use only questions you wrote or are licensed to use. Do not include patient-identifiable data.
