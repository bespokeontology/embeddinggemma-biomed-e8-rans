/-
SPDX-License-Identifier: Apache-2.0
Copyright 2026 The Passive Quantum Memory Authors
Copyright 2026 bespoke ontology (the kitchen)

Wave 13 / Stage I Milestone 5 (`CA-21E`) Lean 4 Dual-Environment Kernel Comparator (`Comparator.lean`).
-/

import Lean

open Lean

private def defNames : List Name := [
  `BespokeOntology.StageIM5.isRans4Tier,
  `BespokeOntology.StageIM5.trackIndex,
  `BespokeOntology.StageIM5.encodeFleetRepo,
  `BespokeOntology.StageIM5.decodeFleetRepo,
  `BespokeOntology.StageIM5.warp32ToWave64,
  `BespokeOntology.StageIM5.wave64ToWarp32,
  `BespokeOntology.StageIM5.e8ScaledCoord,
  `BespokeOntology.StageIM5.tpuV6e8Rans3UsedMiB,
  `BespokeOntology.StageIM5.tpuV6e8CapMiB,
  `BespokeOntology.StageIM5.blackwellTp4AllGddr7UsedMiB
]

private def thmNames : List Name := [
  `BespokeOntology.StageIM5.e8_rans4_rans3_shared_coset_scale_halving,
  `BespokeOntology.StageIM5.warp32x2_wave64_rans64_lane_bijection,
  `BespokeOntology.StageIM5.fleet_12repo_1to1_bijection,
  `BespokeOntology.StageIM5.tpu_v6e8_e8_rans3_all_hbm_zero_spill,
  `BespokeOntology.StageIM5.blackwell_tp4_and_spark3_all_memory_residency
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
  IO.println "[COMPARATOR] 10/10 shared definition kernel ASTs identical (Challenge == Solution)"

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
  IO.println "[COMPARATOR] PASS Solution.lean escape audit (0 forbidden tokens)"

  if let some nbin := nanodaBin then
    IO.FS.createDirAll ".lake"
    let expFile := ".lake/stage_i_m5_comparator.export"
    let cfgFile := ".lake/stage_i_m5_comparator_nanoda.json"
    let leOut ← IO.Process.output {
      cmd := leanExportBin
      args := #["Solution", "--",
        "BespokeOntology.StageIM5.e8_rans4_rans3_shared_coset_scale_halving",
        "BespokeOntology.StageIM5.warp32x2_wave64_rans64_lane_bijection",
        "BespokeOntology.StageIM5.fleet_12repo_1to1_bijection",
        "BespokeOntology.StageIM5.tpu_v6e8_e8_rans3_all_hbm_zero_spill",
        "BespokeOntology.StageIM5.blackwell_tp4_and_spark3_all_memory_residency"]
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
