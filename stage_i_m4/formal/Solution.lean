/-
SPDX-License-Identifier: Apache-2.0
Copyright 2026 The Passive Quantum Memory Authors
Copyright 2026 bespoke ontology (the kitchen)

Apache-2.0 Section 4(b) Modification Notice:
  Machine-checked complete proofs of all 6 Wave 13 / Stage I (`CA-21D`) theorems
  adapting the `Challenge.lean` / `Solution.lean` / `Comparator.lean` architecture from
  `pmhayden/passive-quantum-memory` (`commit 469790f`, `arXiv:2611.21749`, and
  Balasubramanian-Davydova-Lin `arXiv:2605.10943`) via `bespokeontology/passive-quantum-memory`.
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators Matrix

namespace BespokeOntology.StageI

/-- Euclidean inner product `∑ i, x i * y i` on `Fin n → ℝ`. -/
def vecInner {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, x i * y i

/-- Squared Euclidean `ℓ₂` energy `∑ i, (x i)^2` on `Fin n → ℝ`. -/
def l2EnergySq {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, (x i) ^ 2

/-- Real orthogonal gauge isometry `Uᵀ U = I ∧ U Uᵀ = I` (`SO(512)` absorbed `MLA` dressing). -/
def IsOrthIsometry {n : ℕ} (U : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  Uᵀ * U = (1 : Matrix (Fin n) (Fin n) ℝ) ∧ U * Uᵀ = (1 : Matrix (Fin n) (Fin n) ℝ)

/-- Symmetric idempotent orthogonal subspace projector `Pᵀ = P ∧ P * P = P`. -/
def IsSymIdempotent {n : ℕ} (P : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  Pᵀ = P ∧ P * P = P

/-- Squared Gosset `E_8` Voronoi packing radius `(√2 / 2)^2 = 1 / 2`. -/
noncomputable def e8VoronoiRadiusSq : ℝ :=
  (1 : ℝ) / 2

/-- Minimal non-zero Gosset `E_8` lattice norm squared `(√2)^2 = 2` (`240` kissing roots). -/
def e8MinRootNormSq : ℝ :=
  (2 : ℝ)

/-- Strict `TopK` router dominance predicate (`alt < win`). -/
def RouterDominates (winLogit altLogit : ℝ) : Prop :=
  altLogit < winLogit

/-- Kirkwood-Dirac-Lüders (`KDL`) falsified-subspace annihilation operator `P * (I - P)`. -/
def ludersAnnihilate {n : ℕ} (P : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  P * ((1 : Matrix (Fin n) (Fin n) ℝ) - P)

/-- Control-plane vs. taint-subspace coupling operator `P_exec * P_taint`. -/
def taintExecCoupling {n : ℕ} (Pexec Ptaint : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Pexec * Ptaint

/-- Kolmogorov-Pushkin orthogonal innovation residual `(I - Π_{<b}) c`. -/
def innovResidual {n : ℕ} (Pi : Matrix (Fin n) (Fin n) ℝ) (c : Fin n → ℝ) : Fin n → ℝ :=
  ((1 : Matrix (Fin n) (Fin n) ℝ) - Pi).mulVec c

/-- `D_8` even-sum parity bit `(∑_{i < 7} z_i) mod 2` in `{0, 1}` determining `z_8` LSB. -/
def d8ParityBit (z : Fin 7 → ℤ) : ℤ :=
  (∑ i : Fin 7, z i) % 2

/-- Bijective `64-bit` `Engram` `D_8` last-coordinate reconstruction `z_8 = 2 q_8 + parity(z_{0..6})`. -/
def d8ReconstructZ8 (q8 : ℤ) (z : Fin 7 → ℤ) : ℤ :=
  2 * q8 + d8ParityBit z

/-!
## Internal Supporting Lemmas
-/

private lemma vecInner_eq_dotProduct {n : ℕ} (x y : Fin n → ℝ) :
    vecInner x y = dotProduct x y := rfl

private lemma l2EnergySq_eq_vecInner {n : ℕ} (x : Fin n → ℝ) :
    l2EnergySq x = vecInner x x := by
  simp [l2EnergySq, vecInner, sq]

private lemma l2EnergySq_nonneg {n : ℕ} (x : Fin n → ℝ) :
    0 ≤ l2EnergySq x := by
  unfold l2EnergySq
  exact Finset.sum_nonneg (fun i _ => sq_nonneg (x i))

private lemma finite_cauchy_schwarz_sq {n : ℕ} (a b : Fin n → ℝ)
    (hbPos : 0 < l2EnergySq b) :
    (vecInner a b) ^ 2 ≤ l2EnergySq a * l2EnergySq b := by
  set nb : ℝ := l2EnergySq b
  set s : ℝ := vecInner a b
  let w : Fin n → ℝ := fun i => nb * a i - s * b i
  have hwNonneg : 0 ≤ l2EnergySq w := l2EnergySq_nonneg w
  have hwExpand : l2EnergySq w = nb ^ 2 * l2EnergySq a - 2 * nb * s ^ 2 + s ^ 2 * nb := by
    have hPt : ∀ i : Fin n,
        (w i) ^ 2 = (nb ^ 2 * (a i) ^ 2 - 2 * nb * s * (a i * b i)) + s ^ 2 * (b i) ^ 2 := by
      intro i
      dsimp [w]
      ring
    unfold l2EnergySq
    simp only [hPt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    dsimp [nb, s, l2EnergySq, vecInner]
    ring
  nlinarith [hwNonneg, hwExpand, hbPos]

/-!
## Machine-Checked Proofs of All 6 Stage I (`CA-21D`) Theorems
-/

theorem mla_so512_inner_product_isometry
    {n : ℕ} (U : Matrix (Fin n) (Fin n) ℝ) (hU : IsOrthIsometry U) (q c : Fin n → ℝ) :
    vecInner (U.mulVec q) (U.mulVec c) = vecInner q c ∧
    l2EnergySq (U.mulVec c) = l2EnergySq c := by
  have hDot : vecInner (U.mulVec q) (U.mulVec c) = vecInner q c := by
    rw [vecInner_eq_dotProduct, vecInner_eq_dotProduct]
    calc
      dotProduct (U.mulVec q) (U.mulVec c)
          = dotProduct c (Uᵀ.mulVec (U.mulVec q)) := by
              rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]
      _ = dotProduct c ((Uᵀ * U).mulVec q) := by
              rw [Matrix.mulVec_mulVec]
      _ = dotProduct q c := by
              rw [hU.1, Matrix.one_mulVec, dotProduct_comm]
  refine ⟨hDot, ?_⟩
  have hSelf : vecInner (U.mulVec c) (U.mulVec c) = vecInner c c := by
    rw [vecInner_eq_dotProduct, vecInner_eq_dotProduct]
    calc
      dotProduct (U.mulVec c) (U.mulVec c)
          = dotProduct c (Uᵀ.mulVec (U.mulVec c)) := by
              rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]
      _ = dotProduct c ((Uᵀ * U).mulVec c) := by
              rw [Matrix.mulVec_mulVec]
      _ = dotProduct c c := by
              rw [hU.1, Matrix.one_mulVec]
  rw [l2EnergySq_eq_vecInner, l2EnergySq_eq_vecInner, hSelf]

theorem e8_voronoi_dressed_perturbation_trap
    {n : ℕ} (U : Matrix (Fin n) (Fin n) ℝ) (hU : IsOrthIsometry U)
    (v η : Fin n → ℝ)
    (hRoot : e8MinRootNormSq ≤ l2EnergySq v)
    (hVor : l2EnergySq η < e8VoronoiRadiusSq) :
    l2EnergySq (U.mulVec η) <
      l2EnergySq (fun i => (U.mulVec η) i - (U.mulVec v) i) := by
  have hEtaIso : l2EnergySq (U.mulVec η) = l2EnergySq η :=
    (mla_so512_inner_product_isometry U hU η η).2
  have hDiffEq : (fun i => (U.mulVec η) i - (U.mulVec v) i) = U.mulVec (fun i => η i - v i) := by
    show U.mulVec η - U.mulVec v = U.mulVec (η - v)
    rw [Matrix.mulVec_sub]
  have hDiffIso : l2EnergySq (U.mulVec (fun i => η i - v i)) = l2EnergySq (fun i => η i - v i) :=
    (mla_so512_inner_product_isometry U hU (fun i => η i - v i) (fun i => η i - v i)).2
  rw [hEtaIso, hDiffEq, hDiffIso]
  unfold e8MinRootNormSq at hRoot
  unfold e8VoronoiRadiusSq at hVor
  have hvPos : 0 < l2EnergySq v := by linarith
  have hCS : (vecInner η v) ^ 2 ≤ l2EnergySq η * l2EnergySq v :=
    finite_cauchy_schwarz_sq η v hvPos
  have hExpand : l2EnergySq (fun i => η i - v i) =
      l2EnergySq η - 2 * vecInner η v + l2EnergySq v := by
    have hPt : ∀ i : Fin n, (η i - v i) ^ 2 = ((η i) ^ 2 - 2 * (η i * v i)) + (v i) ^ 2 := by
      intro i; ring
    unfold l2EnergySq vecInner
    simp only [hPt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have hTwoS : 2 * vecInner η v < l2EnergySq v := by
    nlinarith [hCS, hRoot, hVor]
  linarith [hExpand, hTwoS]

theorem voronoi_lipschitz_router_topk_invariance
    {m : ℕ} (rBase rPert : Fin m → ℝ) (win alt : Fin m)
    (δ L_R deltaHNormSq : ℝ)
    (hDelta : 0 < δ) (hLR : 0 < L_R)
    (hMargin : rBase alt + δ ≤ rBase win)
    (hLip : ∀ e : Fin m, (rPert e - rBase e) ^ 2 ≤ (L_R ^ 2) * deltaHNormSq)
    (hBound : 4 * (L_R ^ 2) * deltaHNormSq < δ ^ 2) :
    RouterDominates (rPert win) (rPert alt) := by
  unfold RouterDominates
  have hWinSq : (rPert win - rBase win) ^ 2 < (δ / 2) ^ 2 := by
    have h1 := hLip win
    nlinarith [h1, hBound]
  have hAltSq : (rPert alt - rBase alt) ^ 2 < (δ / 2) ^ 2 := by
    have h2 := hLip alt
    nlinarith [h2, hBound]
  have hWinLow : -(δ / 2) < rPert win - rBase win := by
    nlinarith [hWinSq, hDelta]
  have hAltHigh : rPert alt - rBase alt < δ / 2 := by
    nlinarith [hAltSq, hDelta]
  have _ := hLR
  linarith [hMargin, hWinLow, hAltHigh]

theorem kdl_luders_noncommutative_falsification_and_taint_orthogonality
    {n : ℕ} (P Pexec Ptaint : Matrix (Fin n) (Fin n) ℝ)
    (hP : IsSymIdempotent P)
    (hTaint : taintExecCoupling Pexec Ptaint = 0)
    (t : Fin n → ℝ) :
    (∃ P1 P2 : Matrix (Fin 2) (Fin 2) ℝ,
      IsSymIdempotent P1 ∧ IsSymIdempotent P2 ∧ P2 * P1 ≠ P1 * P2) ∧
    ludersAnnihilate P = 0 ∧
    Pexec.mulVec (Ptaint.mulVec t) = 0 ∧
    l2EnergySq (Pexec.mulVec (Ptaint.mulVec t)) = 0 := by
  have hWitness : ∃ P1 P2 : Matrix (Fin 2) (Fin 2) ℝ,
      IsSymIdempotent P1 ∧ IsSymIdempotent P2 ∧ P2 * P1 ≠ P1 * P2 := by
    let P1 : Matrix (Fin 2) (Fin 2) ℝ := !![(1 : ℝ), 0; 0, 0]
    let P2 : Matrix (Fin 2) (Fin 2) ℝ := !![(1 : ℝ) / 2, (1 : ℝ) / 2; (1 : ℝ) / 2, (1 : ℝ) / 2]
    have hP1 : IsSymIdempotent P1 := by
      constructor
      · ext i j; fin_cases i <;> fin_cases j <;> simp [P1]
      · ext i j; fin_cases i <;> fin_cases j <;> simp [P1, Matrix.mul_apply, Fin.sum_univ_two]
    have hP2 : IsSymIdempotent P2 := by
      constructor
      · ext i j; fin_cases i <;> fin_cases j <;> simp [P2]
      · ext i j; fin_cases i <;> fin_cases j <;>
          simp [P2, Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
    have hNe : P2 * P1 ≠ P1 * P2 := by
      intro hEq
      have hEntry := congr_fun (congr_fun hEq 0) 1
      simp [P1, P2, Matrix.mul_apply, Fin.sum_univ_two] at hEntry
    exact ⟨P1, P2, hP1, hP2, hNe⟩
  have hAnn : ludersAnnihilate P = 0 := by
    rw [ludersAnnihilate, Matrix.mul_sub, Matrix.mul_one, hP.2, sub_self]
  have hZeroVec : Pexec.mulVec (Ptaint.mulVec t) = 0 := by
    unfold taintExecCoupling at hTaint
    rw [Matrix.mulVec_mulVec, hTaint, Matrix.zero_mulVec]
  have hZeroEnergy : l2EnergySq (Pexec.mulVec (Ptaint.mulVec t)) = 0 := by
    rw [hZeroVec]
    simp [l2EnergySq]
  exact ⟨hWitness, hAnn, hZeroVec, hZeroEnergy⟩

theorem kolmogorov_orthogonal_pythagorean_split
    {n : ℕ} (Pi : Matrix (Fin n) (Fin n) ℝ) (hPi : IsSymIdempotent Pi) (c : Fin n → ℝ) :
    vecInner (Pi.mulVec c) (innovResidual Pi c) = 0 ∧
    l2EnergySq c = l2EnergySq (Pi.mulVec c) + l2EnergySq (innovResidual Pi c) := by
  have hOrtho : vecInner (Pi.mulVec c) (innovResidual Pi c) = 0 := by
    unfold innovResidual
    rw [vecInner_eq_dotProduct]
    calc
      dotProduct (Pi.mulVec c) (((1 : Matrix (Fin n) (Fin n) ℝ) - Pi).mulVec c)
          = dotProduct c (Piᵀ.mulVec (((1 : Matrix (Fin n) (Fin n) ℝ) - Pi).mulVec c)) := by
              rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
                dotProduct_comm]
      _ = dotProduct c ((Pi * ((1 : Matrix (Fin n) (Fin n) ℝ) - Pi)).mulVec c) := by
              rw [hPi.1, Matrix.mulVec_mulVec]
      _ = 0 := by
              rw [Matrix.mul_sub, Matrix.mul_one, hPi.2, sub_self, Matrix.zero_mulVec]
              simp [dotProduct]
  refine ⟨hOrtho, ?_⟩
  have hSum : ∀ i : Fin n, c i = (Pi.mulVec c) i + (innovResidual Pi c) i := by
    intro i
    unfold innovResidual
    rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    simp
  have hSq : ∀ i : Fin n,
      (c i) ^ 2 = ((Pi.mulVec c) i) ^ 2 +
        2 * ((Pi.mulVec c) i * (innovResidual Pi c) i) + ((innovResidual Pi c) i) ^ 2 := by
    intro i
    rw [hSum i]
    ring
  unfold l2EnergySq
  simp only [hSq, Finset.sum_add_distrib, ← Finset.mul_sum]
  change (∑ x : Fin n, (Pi.mulVec c x) ^ 2 +
    2 * vecInner (Pi.mulVec c) (innovResidual Pi c)) +
    ∑ x : Fin n, (innovResidual Pi c x) ^ 2 =
    (∑ i : Fin n, (Pi.mulVec c i) ^ 2) + ∑ i : Fin n, (innovResidual Pi c i) ^ 2
  rw [hOrtho]
  ring

theorem engram_e8_d8_coset_bijection_and_fp8_operator_bound
    (z : Fin 7 → ℤ) (z8 q8 : ℤ)
    (hEven : ((∑ i : Fin 7, z i) + z8) % 2 = 0)
    {m k : ℕ} (W : Matrix (Fin m) (Fin k) ℝ) (e eHat : Fin k → ℝ)
    (opNormSq epsSq : ℝ) (hOpNonneg : 0 ≤ opNormSq)
    (hOp : ∀ d : Fin k → ℝ, l2EnergySq (W.mulVec d) ≤ opNormSq * l2EnergySq d)
    (hIso : l2EnergySq (fun j => e j - eHat j) ≤ epsSq) :
    d8ReconstructZ8 (z8 / 2) z = z8 ∧
    ((∑ i : Fin 7, z i) + d8ReconstructZ8 q8 z) % 2 = 0 ∧
    (d8ReconstructZ8 q8 z - d8ParityBit z) / 2 = q8 ∧
    l2EnergySq (fun i => (W.mulVec e) i - (W.mulVec eHat) i) ≤ opNormSq * epsSq := by
  have hRec : d8ReconstructZ8 (z8 / 2) z = z8 := by
    unfold d8ReconstructZ8 d8ParityBit
    omega
  have hPar : ((∑ i : Fin 7, z i) + d8ReconstructZ8 q8 z) % 2 = 0 := by
    unfold d8ReconstructZ8 d8ParityBit
    omega
  have hQuot : (d8ReconstructZ8 q8 z - d8ParityBit z) / 2 = q8 := by
    unfold d8ReconstructZ8
    omega
  have hSub : (fun i => (W.mulVec e) i - (W.mulVec eHat) i) = W.mulVec (fun j => e j - eHat j) := by
    show W.mulVec e - W.mulVec eHat = W.mulVec (e - eHat)
    rw [Matrix.mulVec_sub]
  have hBound : l2EnergySq (fun i => (W.mulVec e) i - (W.mulVec eHat) i) ≤ opNormSq * epsSq := by
    rw [hSub]
    have h1 := hOp (fun j => e j - eHat j)
    nlinarith [h1, hIso, hOpNonneg]
  exact ⟨hRec, hPar, hQuot, hBound⟩

end BespokeOntology.StageI
