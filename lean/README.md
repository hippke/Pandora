# Pandora 2 Lean 4 Formalisation

Machine-checked Lean 4 proofs for **Pandora 2** ([Hippke & Heller 2026](https://arxiv.org/abs/2612.24953), Sects. 2–5 and Appendices A–C) and the matching mathematical identities in [`pandoramoon/`](../pandoramoon/).

- **Toolchain:** `leanprover/lean4:v4.37.0-rc1`
- **Dependencies:** `mathlib` (`v4.37.0-rc1`, rev `31ce06eaadf4a200c0e1407c5f10953cf606b8f8`) and [`TauCeti`](https://github.com/TauCetiProject/TauCeti) (rev `d513b84650dd984e737934ea693f6f6a360479be`)
- **Axiom hygiene:** `0` `sorry`, `0` `native_decide`, `0` custom axioms (`propext`, `Classical.choice`, `Quot.sound` only), zero compiler warnings (`warningAsError = true`).
- **Scope & traceability:** See [docs/traceability.md](docs/traceability.md) for the statement-by-statement mapping from every equation in the paper and function in `pandoramoon/` to its Lean theorem, together with explicit scope boundaries.

## Modules

| Track | Module | Paper / Code |
|---|---|---|
| — | `Pandora/Defs.lean` | Shared mathematical definitions matching `paper.tex` and `pandoramoon/` |
| 1 | `Pandora/Vernier/Coords.lean` | Sect. 2.2 Eqs. (2)–(5), Sect. 3 Eq. (15) (`reparam.py`, `sampling.py`) |
| 1 | `Pandora/Vernier/Bounds.lean` | App. A.3 orbit-count bounds & contact-period lower bound (`reparam.py`, `sampling.py`, `kernel.py`) |
| 2 | `Pandora/Vernier/Weight.lean` | Sect. 3, App. A.1–A.2 Jacobian, conditional prior & flatness (`sampling.py`) |
| 2 | `Pandora/Vernier/Evidence.lean` | Sect. 3, App. A.2 Eq. (A.5), App. A.4 exact evidence & posterior preservation (`sampling.py`) |
| 3 | `Pandora/Symmetry/DoubleCover.lean` | Sect. 4, App. B.1–B.2 circular/eccentric symmetries & double cover (`ellipse.py`, `reparam.py`) |
| 4 | `Pandora/Forward/Culling.lean` | Sect. 5, App. C.2 Eqs. (C.1)–(C.3) orbit culling, binary-search window & eclipse bound (`kernel.py`, `eclipse.py`, `ellipse.py`) |
| 4 | `Pandora/Forward/SparseChi2.lean` | App. C.3 Eq. (C.4) sparse $\chi^2$ deficit identity (`kernel.py`) |
| 5 | `Pandora/Sampling/Helpers.lean` | Kipping LD bijection, Horvitz–Thompson thinning & lens centroid (`sampling.py`, `eclipse.py`) |
| — | `Pandora/Theorems.lean` | Headline theorem re-export index |

## Build and Axiom Audit

```bash
cd lean
lake exe cache get
bash .lake/packages/TauCeti/scripts/lake-cache-get.sh .lake/packages/TauCeti
lake build Pandora
lake env lean scripts/audit_axioms.lean
```
