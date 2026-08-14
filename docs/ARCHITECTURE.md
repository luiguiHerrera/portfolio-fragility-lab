# Architecture

## Intended relationship

```text
Python quantitative reference (this repository)
                    |
                    v
Frozen language-neutral conformance fixtures
                    |
                    v
PFL module in the existing Luiguiherrera-web repository
```

The Python implementation will define reference behavior. The website implementation will be developed inside the existing bilingual Next.js application and verified against the same fixtures. No separate website repository is planned.

Portfolio data must remain private by default. Runtime boundaries and concrete package structure will be decided with the first implemented capability.
