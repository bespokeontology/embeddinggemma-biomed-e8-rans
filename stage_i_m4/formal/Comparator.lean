/-
SPDX-License-Identifier: Apache-2.0
Copyright 2026 The Passive Quantum Memory Authors
Copyright 2026 bespoke ontology (the kitchen)

Wave 13 / Stage I (`CA-21D`) Lean 4 Dual-Environment Kernel Comparator (`Comparator.lean`):
  1. Verifies 12/12 shared definitions in `Challenge` and `Solution` have identical kernel ASTs.
  2. Verifies 6/6 Stage I challenge theorems have identical elaborated types & level params.
  3. Verifies 6/6 theorems in `Solution` depend strictly on `propext`, `Quot.sound`, `Classical.choice`.
  4. Verifies 0 forbidden escape tokens in `Solution.lean`.
  5. Runs independent Rust `nanoda_bin` replay (`leanexport` -> `nanoda_bin`) using `.lake/` scratch files.
-/

import Lean

open Lean

private def defNames : List Name := [
  `BespokeOntology.StageI.vecInner,
  `BespokeOntology.StageI.l2EnergySq,
  `BespokeOntology.StageI.IsOrthIsometry,
  `BespokeOntology.StageI.IsSymIdempotent,
  `BespokeOntology.StageI.e8VoronoiRadiusSq,
  `BespokeOntology.StageI.e8MinRootNormSq,
  `BespokeOntology.StageI.RouterDominates,
  `BespokeOntology.StageI.ludersAnnihilate,
  `BespokeOntology.StageI.taintExecCoupling,
  `BespokeOntology.StageI.innovResidual,
  `BespokeOntology.StageI.d8ParityBit,
  `BespokeOntology.StageI.d8ReconstructZ8
]

private def thmNames : List Name := [
  `BespokeOntology.StageI.mla_so512_inner_product_isometry,
  `BespokeOntology.StageI.e8_voronoi_dressed_perturbation_trap,
  `BespokeOntology.StageI.voronoi_lipschitz_router_topk_invariance,
  `BespokeOntology.StageI.kdl_luders_noncommutative_falsification_and_taint_orthogonality,
  `BespokeOntology.StageI.kolmogorov_orthogonal_pythagorean_split,
  `BespokeOntology.StageI.engram_e8_d8_coset_bijection_and_fp8_operator_bound
]

private def permittedAxioms : List Name := [
  `propext,
  `Quot.sound,
  `Classical.choice
]

private partial def collectAxiomsDfs (env : Environment) (n : Name)
    (visited : NameSet) (axioms : NameSet) : (NameSet × NameSet) :=
  if visited.contains n then (visited, axioms)
  else
    let visited := visited.insert n
    match env.find? n with
    | none => (visited, axioms)
    | some (.axiomInfo _) => (visited, axioms.insert n)
    | some ci =>
      let deps := ci.type.getUsedConstants ++
        (match ci.value? with | some v => v.getUsedConstants | none => #[])
      deps.foldl (fun (v, a) d => collectAxiomsDfs env d v a) (visited, axioms)

private def collectAxiomsFor (env : Environment) (n : Name) : List Name :=
  (collectAxiomsDfs env n {} {}).2.toList

private def checkNoForbiddenTokens (src : String) : List String :=
  let forbidden := ["sorry", "admit", "native_decide", "implemented_by", "skipKernelTC", "@[extern]", "unsafe ", "axiom ", "partial "]
  forbidden.filter fun tok => (src.splitOn tok).length > 1

def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  let mut nanodaBin : Option String := none
  let mut leanExportBin : String := "leanexport"
  let mut solutionPath : String := "Solution.lean"
  let mut i := 0
  while i < args.length do
    match args[i]? with
    | some "--nanoda" =>
      nanodaBin := args[i + 1]?
      i := i + 2
    | some "--leanexport" =>
      if let some p := args[i + 1]? then leanExportBin := p
      i := i + 2
    | some "--solution" =>
      if let some p := args[i + 1]? then solutionPath := p
      i := i + 2
    | _ =>
      i := i + 1

  let envChal ← importModules #[{ module := `Challenge }] {} (trustLevel := 0)
  let envSol  ← importModules #[{ module := `Solution  }] {} (trustLevel := 0)

  for dn in defNames do
    match envChal.find? dn, envSol.find? dn with
    | some ciC, some ciS =>
      if ciC.levelParams != ciS.levelParams || ciC.type != ciS.type then
        IO.eprintln s!"FAIL: definition signature mismatch for {dn}"
        return 1
      match ciC.value?, ciS.value? with
      | some vC, some vS =>
        if vC != vS then
          IO.eprintln s!"FAIL: definition body mismatch for {dn}"
          return 1
      | _, _ =>
        IO.eprintln s!"FAIL: missing definition body for {dn}"
        return 1
    | _, _ =>
      IO.eprintln s!"FAIL: definition {dn} missing from Challenge or Solution"
      return 1
  IO.println "[COMPARATOR] 12/12 shared definition kernel ASTs identical (Challenge == Solution)"

  for tn in thmNames do
    match envChal.find? tn, envSol.find? tn with
    | some ciC, some ciS =>
      if ciC.levelParams != ciS.levelParams || ciC.type != ciS.type then
        IO.eprintln s!"FAIL: theorem statement mismatch for {tn}"
        return 1
      let axs := collectAxiomsFor envSol tn
      let bad := axs.filter fun a => !(permittedAxioms.contains a)
      if !bad.isEmpty then
        IO.eprintln s!"FAIL: theorem {tn} uses unpermitted axioms: {bad}"
        return 1
      IO.println s!"[COMPARATOR] PASS theorem {tn} | axioms={axs}"
    | _, _ =>
      IO.eprintln s!"FAIL: theorem {tn} missing from Challenge or Solution"
      return 1

  let solSrc ← IO.FS.readFile solutionPath
  let hits := checkNoForbiddenTokens solSrc
  if !hits.isEmpty then
    IO.eprintln s!"FAIL: forbidden escape tokens in {solutionPath}: {hits}"
    return 1
  IO.println "[COMPARATOR] PASS Solution.lean escape audit (0 forbidden tokens; Challenge.lean carries 6 specification sorry stubs)"

  if let some nbin := nanodaBin then
    IO.FS.createDirAll ".lake"
    let expFile := ".lake/stage_i_m4_comparator.export"
    let cfgFile := ".lake/stage_i_m4_comparator_nanoda.json"
    let leOut ← IO.Process.output {
      cmd := leanExportBin
      args := #["Solution", "--",
        "BespokeOntology.StageI.mla_so512_inner_product_isometry",
        "BespokeOntology.StageI.e8_voronoi_dressed_perturbation_trap",
        "BespokeOntology.StageI.voronoi_lipschitz_router_topk_invariance",
        "BespokeOntology.StageI.kdl_luders_noncommutative_falsification_and_taint_orthogonality",
        "BespokeOntology.StageI.kolmogorov_orthogonal_pythagorean_split",
        "BespokeOntology.StageI.engram_e8_d8_coset_bijection_and_fp8_operator_bound"]
    }
    if leOut.exitCode != 0 then
      IO.eprintln s!"FAIL: leanexport exited {leOut.exitCode}: {leOut.stderr}"
      return 1
    IO.FS.writeFile expFile leOut.stdout
    let cfgJson := "{\"export_file_path\":\"" ++ expFile ++ "\",\"use_stdin\":false,\"permitted_axioms\":[\"propext\",\"Quot.sound\",\"Classical.choice\"],\"unpermitted_axiom_hard_error\":true,\"enable_partitions\":false,\"nat_extension\":true,\"string_extension\":true,\"pp_decl_depth\":0,\"pp_options\":{},\"pp_to_stdout\":false,\"print_success_message\":true}\n"
    IO.FS.writeFile cfgFile cfgJson
    let nOut ← IO.Process.output { cmd := nbin, args := #[cfgFile] }
    if nOut.exitCode != 0 then
      IO.eprintln s!"FAIL: nanoda_bin exited {nOut.exitCode}: {nOut.stdout} {nOut.stderr}"
      return 1
    IO.println "[COMPARATOR] PASS independent Rust nanoda_bin kernel verification (rc=0)"

  IO.println "[COMPARATOR] ALL_GATES_PASSED"
  return 0
