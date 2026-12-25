import Lean
import Lean.Util.CollectAxioms
import Pandora

open Lean

#eval show CoreM Unit from do
  let env ← getEnv
  let allowed : NameSet :=
    NameSet.empty.insert ``propext |>.insert ``Classical.choice |>.insert ``Quot.sound
  let mut checked := 0
  let mut theorems := 0
  let mut bad : Array (Name × Array Name) := #[]
  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    if modName.getRoot == `Pandora then
      let modData := env.header.moduleData[modIdx]!
      for n in modData.constNames do
        if !n.isInternal && !n.isInternalDetail then
          if let some ci := env.find? n then
            checked := checked + 1
            if ci.isTheorem then theorems := theorems + 1
            let axs ← collectAxioms n
            let extra := axs.filter fun ax => !allowed.contains ax
            if !extra.isEmpty then
              bad := bad.push (n, extra)
  IO.println s!"Audited {checked} declarations ({theorems} theorems) across all Pandora.* modules"
  IO.println s!"Declarations with non-standard axioms (sorryAx/custom/native_decide): {bad.size}"
  for (n, extra) in bad[:20] do
    IO.println s!"  BAD: {n} -> {extra}"
  if bad.size > 0 then
    throwError "AXIOM AUDIT FAILED"
