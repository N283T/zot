/-!
  Pure Lean 4 (zero Mathlib, zero sorry, zero custom axioms) soundness proofs
  for Entropic Sinkhorn Optimal Transport and Gromov-Wasserstein distortion.

  Theorems proved over Lean 4's exact rational type `Rat`:
  1. Non-negativity of transport plans (`T_ij = u_i * K_ij * v_j >= 0`) and
     transport cost (`sum_{i,j} T_ij * C_ij >= 0`).
  2. Exact marginal conservation of Sinkhorn row/column scaling updates and
     total mass conservation (`sum_i a_i = sum_j b_j`).
  3. Sinkhorn divergence zero-on-diagonal (`S_eps(mu, mu) = 0`), symmetry
     (`S_eps(mu, nu) = S_eps(nu, mu)`), and transpose symmetry of transport cost
     under symmetric ground cost.
  4. Gromov-Wasserstein squared-loss relabeling invariance under arbitrary
     bijections of both source and target spaces.
  5. Fused Gromov-Wasserstein (FGW) soundness: non-negativity, exact boundary
     reductions (alpha = 0 -> OT, alpha = 1 -> GW), exact domain-swap symmetry,
     relabeling invariance, convex-combination lower bound, and affinity /
     convexity / monotonicity in alpha for fixed coupling T.
-/

namespace ZotSoundness

/-! ### Finite sums over `List` and `Fin n` -/

def listSum : List Rat → Rat
  | [] => 0
  | x :: xs => x + listSum xs

def finSum (n : Nat) (f : Fin n → Rat) : Rat :=
  listSum ((List.finRange n).map f)

theorem listSum_nil : listSum [] = 0 := rfl

theorem listSum_cons (x : Rat) (xs : List Rat) :
    listSum (x :: xs) = x + listSum xs := rfl

theorem listSum_append (xs ys : List Rat) :
    listSum (xs ++ ys) = listSum xs + listSum ys := by
  induction xs with
  | nil => simp [listSum, Rat.zero_add]
  | cons x xs ih =>
    simp [listSum, ih, Rat.add_assoc]

theorem listSum_perm {xs ys : List Rat} (h : xs.Perm ys) :
    listSum xs = listSum ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [listSum, ih]
  | swap x y l =>
    simp only [listSum]
    rw [← Rat.add_assoc, Rat.add_comm y x, Rat.add_assoc]
  | trans _ _ ih1 ih2 => exact Eq.trans ih1 ih2

theorem listSum_nonneg {xs : List Rat} (h : ∀ x ∈ xs, 0 ≤ x) :
    0 ≤ listSum xs := by
  induction xs with
  | nil => exact Rat.le_refl
  | cons x xs ih =>
    simp only [listSum]
    have hx : 0 ≤ x := h x (by simp)
    have hxs : 0 ≤ listSum xs := ih (fun y hy => h y (by simp [hy]))
    exact Rat.add_nonneg hx hxs

theorem listSum_map_add {α : Type} (xs : List α) (f g : α → Rat) :
    listSum (xs.map (fun x => f x + g x)) = listSum (xs.map f) + listSum (xs.map g) := by
  induction xs with
  | nil => simp [listSum, Rat.zero_add]
  | cons x xs ih =>
    simp only [List.map_cons, listSum, ih]
    rw [Rat.add_assoc, Rat.add_assoc]
    congr 1
    rw [← Rat.add_assoc, Rat.add_comm (g x) (listSum (xs.map f)), Rat.add_assoc]

theorem listSum_map_mul_left {α : Type} (xs : List α) (c : Rat) (f : α → Rat) :
    listSum (xs.map (fun x => c * f x)) = c * listSum (xs.map f) := by
  induction xs with
  | nil => simp [listSum, Rat.mul_zero]
  | cons x xs ih =>
    simp only [List.map_cons, listSum, ih, Rat.mul_add]

theorem listSum_map_mul_right {α : Type} (xs : List α) (f : α → Rat) (c : Rat) :
    listSum (xs.map (fun x => f x * c)) = listSum (xs.map f) * c := by
  induction xs with
  | nil => simp [listSum, Rat.zero_mul]
  | cons x xs ih =>
    simp only [List.map_cons, listSum, ih, Rat.add_mul]

theorem listSum_swap {α β : Type} (xs : List α) (ys : List β) (f : α → β → Rat) :
    listSum (xs.map (fun x => listSum (ys.map (fun y => f x y)))) =
    listSum (ys.map (fun y => listSum (xs.map (fun x => f x y)))) := by
  induction xs with
  | nil =>
    simp only [List.map_nil, listSum]
    induction ys with
    | nil => rfl
    | cons y ys ih =>
      simp only [List.map_cons, listSum]
      rw [← ih, Rat.zero_add]
  | cons x xs ih =>
    simp only [List.map_cons, listSum, ih]
    rw [← listSum_map_add]

theorem finSum_nonneg {n : Nat} {f : Fin n → Rat} (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum n f := by
  apply listSum_nonneg
  intro x hx
  rcases List.mem_map.mp hx with ⟨i, _, rfl⟩
  exact h i

theorem finSum_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  unfold finSum
  congr 1
  exact List.map_congr_left (fun i _ => h i)

theorem finSum_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    finSum n (fun i => c * f i) = c * finSum n f :=
  listSum_map_mul_left (List.finRange n) c f

theorem finSum_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    finSum n (fun i => f i * c) = finSum n f * c :=
  listSum_map_mul_right (List.finRange n) f c

theorem finSum_swap {n m : Nat} (f : Fin n → Fin m → Rat) :
    finSum n (fun i => finSum m (fun j => f i j)) =
    finSum m (fun j => finSum n (fun i => f i j)) :=
  listSum_swap (List.finRange n) (List.finRange m) f

/-! ### 1. Non-negativity of transport plan and transport cost -/

def transportPlan (n m : Nat) (u : Fin n → Rat) (v : Fin m → Rat)
    (K : Fin n → Fin m → Rat) (i : Fin n) (j : Fin m) : Rat :=
  u i * K i j * v j

def transportCost (n m : Nat) (T C : Fin n → Fin m → Rat) : Rat :=
  finSum n (fun i => finSum m (fun j => T i j * C i j))

theorem plan_entry_nonneg {n m : Nat}
    {u : Fin n → Rat} {v : Fin m → Rat} {K : Fin n → Fin m → Rat}
    (hu : ∀ i, 0 ≤ u i) (hv : ∀ j, 0 ≤ v j) (hK : ∀ i j, 0 ≤ K i j)
    (i : Fin n) (j : Fin m) :
    0 ≤ transportPlan n m u v K i j := by
  unfold transportPlan
  exact Rat.mul_nonneg (Rat.mul_nonneg (hu i) (hK i j)) (hv j)

theorem transport_cost_nonneg {n m : Nat}
    {T C : Fin n → Fin m → Rat}
    (hT : ∀ i j, 0 ≤ T i j) (hC : ∀ i j, 0 ≤ C i j) :
    0 ≤ transportCost n m T C := by
  unfold transportCost
  apply finSum_nonneg
  intro i
  apply finSum_nonneg
  intro j
  exact Rat.mul_nonneg (hT i j) (hC i j)

/-! ### 2. Marginal conservation and total mass conservation -/

def rowSum (n m : Nat) (T : Fin n → Fin m → Rat) (i : Fin n) : Rat :=
  finSum m (fun j => T i j)

def colSum (n m : Nat) (T : Fin n → Fin m → Rat) (j : Fin m) : Rat :=
  finSum n (fun i => T i j)

theorem sinkhorn_row_scale_conserves {n m : Nat}
    (a : Fin n → Rat) (v : Fin m → Rat) (K : Fin n → Fin m → Rat) (i : Fin n)
    (hpos : finSum m (fun j => K i j * v j) ≠ 0) :
    let u_new : Fin n → Rat := fun r => a r / finSum m (fun j => K r j * v j)
    rowSum n m (transportPlan n m u_new v K) i = a i := by
  intro u_new
  unfold rowSum transportPlan
  have hrew : finSum m (fun j => u_new i * K i j * v j) =
      finSum m (fun j => u_new i * (K i j * v j)) :=
    finSum_congr (fun j => Rat.mul_assoc _ _ _)
  rw [hrew, finSum_mul_left]
  exact Rat.div_mul_cancel hpos

theorem sinkhorn_col_scale_conserves {n m : Nat}
    (b : Fin m → Rat) (u : Fin n → Rat) (K : Fin n → Fin m → Rat) (j : Fin m)
    (hpos : finSum n (fun i => u i * K i j) ≠ 0) :
    let v_new : Fin m → Rat := fun c => b c / finSum n (fun i => u i * K i c)
    colSum n m (transportPlan n m u v_new K) j = b j := by
  intro v_new
  unfold colSum transportPlan
  rw [finSum_mul_right]
  have hcomm : finSum n (fun i => u i * K i j) * v_new j =
      v_new j * finSum n (fun i => u i * K i j) := Rat.mul_comm _ _
  rw [hcomm]
  exact Rat.div_mul_cancel hpos

theorem total_mass_conservation {n m : Nat}
    (a : Fin n → Rat) (b : Fin m → Rat) (T : Fin n → Fin m → Rat)
    (hrow : ∀ i, rowSum n m T i = a i)
    (hcol : ∀ j, colSum n m T j = b j) :
    finSum n a = finSum m b := by
  calc
    finSum n a = finSum n (fun i => rowSum n m T i) := finSum_congr (fun i => (hrow i).symm)
    _ = finSum n (fun i => finSum m (fun j => T i j)) := rfl
    _ = finSum m (fun j => finSum n (fun i => T i j)) := finSum_swap T
    _ = finSum m (fun j => colSum n m T j) := rfl
    _ = finSum m b := finSum_congr hcol

/-! ### 3. Sinkhorn divergence symmetry, zero-on-diagonal, and transpose symmetry -/

def sinkhornDiv {α : Type} (ot : α → α → Rat) (μ ν : α) : Rat :=
  ot μ ν - (ot μ μ + ot ν ν) / 2

theorem sinkhornDiv_self {α : Type} (ot : α → α → Rat) (μ : α) :
    sinkhornDiv ot μ μ = 0 := by
  unfold sinkhornDiv
  have h2ne : (2 : Rat) ≠ 0 := by decide
  have hhalf : (ot μ μ + ot μ μ) / 2 = ot μ μ := by
    have h2 : ot μ μ + ot μ μ = ot μ μ * 2 := by
      have h1 : (2 : Rat) = 1 + 1 := by
        show ((2 : Nat) : Rat) = ((1 : Nat) : Rat) + ((1 : Nat) : Rat)
        rw [← Rat.natCast_add]
      rw [h1, Rat.mul_add, Rat.mul_one]
    rw [h2]
    exact Rat.mul_div_cancel h2ne
  rw [hhalf]
  exact Rat.sub_self

theorem sinkhornDiv_symm {α : Type} (ot : α → α → Rat) (μ ν : α)
    (hsym : ot μ ν = ot ν μ) :
    sinkhornDiv ot μ ν = sinkhornDiv ot ν μ := by
  unfold sinkhornDiv
  rw [hsym, Rat.add_comm (ot μ μ) (ot ν ν)]

theorem transportCost_transpose_symm {n : Nat}
    (T C : Fin n → Fin n → Rat)
    (hC : ∀ i j, C i j = C j i) :
    transportCost n n (fun j i => T i j) C = transportCost n n T C := by
  unfold transportCost
  rw [finSum_swap]
  exact finSum_congr (fun i => finSum_congr (fun j => by rw [hC j i]))

/-! ### 4. Gromov-Wasserstein squared-loss relabeling invariance -/

structure FinBijection (n : Nat) where
  toFun : Fin n → Fin n
  invFun : Fin n → Fin n
  left_inv : ∀ i, invFun (toFun i) = i
  right_inv : ∀ i, toFun (invFun i) = i

theorem finBijection_injective {n : Nat} (σ : FinBijection n) :
    Function.Injective σ.toFun := by
  intro a b h
  have := congrArg σ.invFun h
  simpa [σ.left_inv] using this

theorem count_eq_one_of_nodup_mem {α : Type} [BEq α] [LawfulBEq α]
    {xs : List α} {x : α} (hn : xs.Nodup) (hm : x ∈ xs) :
    xs.count x = 1 := by
  induction xs with
  | nil => cases hm
  | cons a as ih =>
    rw [List.nodup_cons] at hn
    rcases hn with ⟨ha_not, has⟩
    rcases List.mem_cons.mp hm with rfl | hmem
    · have hzero : as.count x = 0 := List.count_eq_zero.mpr ha_not
      simp [List.count_cons_self, hzero]
    · have hne : a ≠ x := fun h => ha_not (h ▸ hmem)
      rw [List.count_cons_of_ne hne]
      exact ih has hmem

theorem nodup_map_injective {α β : Type} {f : α → β} (hinj : ∀ a b, f a = f b → a = b)
    {xs : List α} (hn : xs.Nodup) : (xs.map f).Nodup := by
  induction xs with
  | nil => exact List.nodup_nil
  | cons a as ih =>
    rw [List.nodup_cons] at hn
    rcases hn with ⟨ha_not, has⟩
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih has⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨b, hb, hfb⟩
    exact ha_not (hinj b a hfb ▸ hb)

theorem finRange_map_perm {n : Nat} (σ : FinBijection n) :
    ((List.finRange n).map σ.toFun).Perm (List.finRange n) := by
  have hnodup_src : (List.finRange n).Nodup := List.nodup_finRange n
  have hnodup_map : ((List.finRange n).map σ.toFun).Nodup :=
    nodup_map_injective (fun a b h => finBijection_injective σ h) hnodup_src
  apply (List.perm_iff_count).mpr
  intro x
  have hmem_map : x ∈ (List.finRange n).map σ.toFun := by
    refine List.mem_map.mpr ⟨σ.invFun x, List.mem_finRange _, σ.right_inv x⟩
  have hmem_src : x ∈ List.finRange n := List.mem_finRange x
  rw [count_eq_one_of_nodup_mem hnodup_map hmem_map,
      count_eq_one_of_nodup_mem hnodup_src hmem_src]

theorem finSum_perm {n : Nat} (σ : FinBijection n) (f : Fin n → Rat) :
    finSum n (fun i => f (σ.toFun i)) = finSum n f := by
  unfold finSum
  have hmap : (List.finRange n).map (fun i => f (σ.toFun i)) =
      ((List.finRange n).map σ.toFun).map f := by
    simp [List.map_map, Function.comp_def]
  rw [hmap]
  exact listSum_perm ((finRange_map_perm σ).map f)

def gwLoss (n m : Nat)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (T : Fin n → Fin m → Rat) : Rat :=
  finSum n (fun i =>
    finSum m (fun j =>
      finSum n (fun k =>
        finSum m (fun l =>
          (C1 i k - C2 j l) * (C1 i k - C2 j l) * T i j * T k l))))

theorem gwLoss_relabeling_invariant {n m : Nat}
    (σ : FinBijection n) (τ : FinBijection m)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (T : Fin n → Fin m → Rat) :
    gwLoss n m
      (fun i k => C1 (σ.toFun i) (σ.toFun k))
      (fun j l => C2 (τ.toFun j) (τ.toFun l))
      (fun i j => T (σ.toFun i) (τ.toFun j))
    = gwLoss n m C1 C2 T := by
  unfold gwLoss
  have step4 : ∀ i j k,
      finSum m (fun l =>
        (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) (τ.toFun l)) *
        (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) (τ.toFun l)) *
        T (σ.toFun i) (τ.toFun j) * T (σ.toFun k) (τ.toFun l))
      = finSum m (fun l =>
        (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) l) *
        (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) l) *
        T (σ.toFun i) (τ.toFun j) * T (σ.toFun k) l) :=
    fun i j k => finSum_perm τ (fun l =>
      (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) l) *
      (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) l) *
      T (σ.toFun i) (τ.toFun j) * T (σ.toFun k) l)
  have step3 : ∀ i j,
      finSum n (fun k =>
        finSum m (fun l =>
          (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) l) *
          (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) l) *
          T (σ.toFun i) (τ.toFun j) * T (σ.toFun k) l))
      = finSum n (fun k =>
        finSum m (fun l =>
          (C1 (σ.toFun i) k - C2 (τ.toFun j) l) *
          (C1 (σ.toFun i) k - C2 (τ.toFun j) l) *
          T (σ.toFun i) (τ.toFun j) * T k l)) :=
    fun i j => finSum_perm σ (fun k =>
      finSum m (fun l =>
        (C1 (σ.toFun i) k - C2 (τ.toFun j) l) *
        (C1 (σ.toFun i) k - C2 (τ.toFun j) l) *
        T (σ.toFun i) (τ.toFun j) * T k l))
  have step2 : ∀ i,
      finSum m (fun j =>
        finSum n (fun k =>
          finSum m (fun l =>
            (C1 (σ.toFun i) k - C2 (τ.toFun j) l) *
            (C1 (σ.toFun i) k - C2 (τ.toFun j) l) *
            T (σ.toFun i) (τ.toFun j) * T k l)))
      = finSum m (fun j =>
        finSum n (fun k =>
          finSum m (fun l =>
            (C1 (σ.toFun i) k - C2 j l) *
            (C1 (σ.toFun i) k - C2 j l) *
            T (σ.toFun i) j * T k l))) :=
    fun i => finSum_perm τ (fun j =>
      finSum n (fun k =>
        finSum m (fun l =>
          (C1 (σ.toFun i) k - C2 j l) *
          (C1 (σ.toFun i) k - C2 j l) *
          T (σ.toFun i) j * T k l)))
  calc
    finSum n (fun i => finSum m (fun j => finSum n (fun k => finSum m (fun l =>
        (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) (τ.toFun l)) *
        (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) (τ.toFun l)) *
        T (σ.toFun i) (τ.toFun j) * T (σ.toFun k) (τ.toFun l)))))
      = finSum n (fun i => finSum m (fun j => finSum n (fun k => finSum m (fun l =>
        (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) l) *
        (C1 (σ.toFun i) (σ.toFun k) - C2 (τ.toFun j) l) *
        T (σ.toFun i) (τ.toFun j) * T (σ.toFun k) l)))) :=
          finSum_congr (fun i => finSum_congr (fun j => finSum_congr (fun k => step4 i j k)))
    _ = finSum n (fun i => finSum m (fun j => finSum n (fun k => finSum m (fun l =>
        (C1 (σ.toFun i) k - C2 (τ.toFun j) l) *
        (C1 (σ.toFun i) k - C2 (τ.toFun j) l) *
        T (σ.toFun i) (τ.toFun j) * T k l)))) :=
          finSum_congr (fun i => finSum_congr (fun j => step3 i j))
    _ = finSum n (fun i => finSum m (fun j => finSum n (fun k => finSum m (fun l =>
        (C1 (σ.toFun i) k - C2 j l) *
        (C1 (σ.toFun i) k - C2 j l) *
        T (σ.toFun i) j * T k l)))) :=
          finSum_congr step2
    _ = finSum n (fun i => finSum m (fun j => finSum n (fun k => finSum m (fun l =>
        (C1 i k - C2 j l) * (C1 i k - C2 j l) * T i j * T k l)))) :=
          finSum_perm σ (fun i => finSum m (fun j => finSum n (fun k => finSum m (fun l =>
            (C1 i k - C2 j l) * (C1 i k - C2 j l) * T i j * T k l))))

/-! ### 5. Fused Gromov-Wasserstein (FGW) soundness theorems -/

def fgwLoss (n m : Nat) (alpha : Rat)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M : Fin n → Fin m → Rat) (T : Fin n → Fin m → Rat) : Rat :=
  (1 - alpha) * transportCost n m T M + alpha * gwLoss n m C1 C2 T

theorem rat_sub_eq_add_neg (a b : Rat) : a - b = a + (-b) :=
  Rat.sub_eq_add_neg a b

theorem rat_add_neg_cancel (a : Rat) : a + (-a) = 0 := by
  rw [← Rat.sub_eq_add_neg]
  exact Rat.sub_self

theorem rat_neg_mul_neg (a b : Rat) : (-a) * (-b) = a * b := by
  rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg]

theorem rat_sub_nonneg_of_le {a b : Rat} (h : a ≤ b) : 0 ≤ b - a := by
  have h1 : a + (-a) ≤ b + (-a) := (Rat.add_le_add_right (c := -a)).mpr h
  rw [rat_add_neg_cancel, ← Rat.sub_eq_add_neg] at h1
  exact h1

theorem rat_le_of_sub_nonneg {a b : Rat} (h : 0 ≤ b - a) : a ≤ b := by
  have h1 : 0 + a ≤ (b - a) + a := (Rat.add_le_add_right (c := a)).mpr h
  rw [Rat.zero_add, Rat.sub_eq_add_neg, Rat.add_assoc, Rat.add_comm (-a) a,
      rat_add_neg_cancel, Rat.add_zero] at h1
  exact h1

theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  rcases (@Rat.le_total 0 x) with h | h
  · exact Rat.mul_nonneg h h
  · have hneg : 0 ≤ -x := by
      have hsub := rat_sub_nonneg_of_le h
      rw [Rat.sub_eq_add_neg, Rat.zero_add] at hsub
      exact hsub
    rw [← rat_neg_mul_neg x x]
    exact Rat.mul_nonneg hneg hneg

theorem rat_mul_le_mul_of_nonneg_left {a b c : Rat} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  apply rat_le_of_sub_nonneg
  have hsub : c * b - c * a = c * (b - a) := by
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg]
  rw [hsub]
  exact Rat.mul_nonneg hc (rat_sub_nonneg_of_le hab)

theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) :
    a + c ≤ b + d := by
  have hab : a + c ≤ b + c := (Rat.add_le_add_right (c := c)).mpr h1
  have hcd : b + c ≤ b + d := by
    rw [Rat.add_comm b c, Rat.add_comm b d]
    exact (Rat.add_le_add_right (c := b)).mpr h2
  exact Rat.le_trans hab hcd

theorem rat_sub_sq_comm (a b : Rat) : (b - a) * (b - a) = (a - b) * (a - b) := by
  have hneg : b - a = -(a - b) := by
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add, Rat.neg_neg, Rat.add_comm]
  rw [hneg, rat_neg_mul_neg]

theorem gwLoss_nonneg {n m : Nat}
    {C1 : Fin n → Fin n → Rat} {C2 : Fin m → Fin m → Rat}
    {T : Fin n → Fin m → Rat}
    (hT : ∀ i j, 0 ≤ T i j) :
    0 ≤ gwLoss n m C1 C2 T := by
  unfold gwLoss
  apply finSum_nonneg; intro i
  apply finSum_nonneg; intro j
  apply finSum_nonneg; intro k
  apply finSum_nonneg; intro l
  exact Rat.mul_nonneg
    (Rat.mul_nonneg (rat_sq_nonneg (C1 i k - C2 j l)) (hT i j))
    (hT k l)

theorem fgwLoss_nonneg {n m : Nat}
    {alpha : Rat} (h0 : 0 ≤ alpha) (h1 : alpha ≤ 1)
    {C1 : Fin n → Fin n → Rat} {C2 : Fin m → Fin m → Rat}
    {M T : Fin n → Fin m → Rat}
    (hM : ∀ i j, 0 ≤ M i j) (hT : ∀ i j, 0 ≤ T i j) :
    0 ≤ fgwLoss n m alpha C1 C2 M T := by
  unfold fgwLoss
  have h1a : 0 ≤ 1 - alpha := rat_sub_nonneg_of_le h1
  exact Rat.add_nonneg
    (Rat.mul_nonneg h1a (transport_cost_nonneg hT hM))
    (Rat.mul_nonneg h0 (gwLoss_nonneg hT))

theorem fgwLoss_alpha_zero {n m : Nat}
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat) :
    fgwLoss n m 0 C1 C2 M T = transportCost n m T M := by
  unfold fgwLoss
  have h10 : (1 : Rat) - 0 = 1 := by
    rw [Rat.sub_eq_add_neg, Rat.neg_zero, Rat.add_zero]
  rw [h10, Rat.one_mul, Rat.zero_mul, Rat.add_zero]

theorem fgwLoss_alpha_one {n m : Nat}
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat) :
    fgwLoss n m 1 C1 C2 M T = gwLoss n m C1 C2 T := by
  unfold fgwLoss
  have h11 : (1 : Rat) - 1 = 0 := Rat.sub_self
  rw [h11, Rat.zero_mul, Rat.one_mul, Rat.zero_add]

theorem transportCost_swap_symm {n m : Nat}
    (T M : Fin n → Fin m → Rat) :
    transportCost m n (fun j i => T i j) (fun j i => M i j) = transportCost n m T M := by
  unfold transportCost
  exact finSum_swap (fun j i => T i j * M i j)

theorem gwLoss_swap_symm {n m : Nat}
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (T : Fin n → Fin m → Rat) :
    gwLoss m n C2 C1 (fun j i => T i j) = gwLoss n m C1 C2 T := by
  unfold gwLoss
  have hinner : ∀ j i,
      finSum m (fun l => finSum n (fun k =>
        (C2 j l - C1 i k) * (C2 j l - C1 i k) * T i j * T k l)) =
      finSum n (fun k => finSum m (fun l =>
        (C1 i k - C2 j l) * (C1 i k - C2 j l) * T i j * T k l)) := by
    intro j i
    rw [finSum_swap]
    exact finSum_congr (fun k => finSum_congr (fun l => by rw [rat_sub_sq_comm]))
  calc
    finSum m (fun j => finSum n (fun i =>
        finSum m (fun l => finSum n (fun k =>
          (C2 j l - C1 i k) * (C2 j l - C1 i k) * T i j * T k l))))
      = finSum m (fun j => finSum n (fun i =>
        finSum n (fun k => finSum m (fun l =>
          (C1 i k - C2 j l) * (C1 i k - C2 j l) * T i j * T k l)))) :=
        finSum_congr (fun j => finSum_congr (fun i => hinner j i))
    _ = finSum n (fun i => finSum m (fun j =>
        finSum n (fun k => finSum m (fun l =>
          (C1 i k - C2 j l) * (C1 i k - C2 j l) * T i j * T k l)))) :=
        finSum_swap _

theorem fgwLoss_swap_symm {n m : Nat} (alpha : Rat)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat) :
    fgwLoss m n alpha C2 C1 (fun j i => M i j) (fun j i => T i j) =
    fgwLoss n m alpha C1 C2 M T := by
  unfold fgwLoss
  rw [transportCost_swap_symm, gwLoss_swap_symm]

theorem transportCost_relabeling_invariant {n m : Nat}
    (σ : FinBijection n) (τ : FinBijection m)
    (T M : Fin n → Fin m → Rat) :
    transportCost n m
      (fun i j => T (σ.toFun i) (τ.toFun j))
      (fun i j => M (σ.toFun i) (τ.toFun j))
    = transportCost n m T M := by
  unfold transportCost
  have step : ∀ i,
      finSum m (fun j => T (σ.toFun i) (τ.toFun j) * M (σ.toFun i) (τ.toFun j)) =
      finSum m (fun j => T (σ.toFun i) j * M (σ.toFun i) j) :=
    fun i => finSum_perm τ (fun j => T (σ.toFun i) j * M (σ.toFun i) j)
  rw [finSum_congr step]
  exact finSum_perm σ (fun i => finSum m (fun j => T i j * M i j))

theorem fgwLoss_relabeling_invariant {n m : Nat} (alpha : Rat)
    (σ : FinBijection n) (τ : FinBijection m)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat) :
    fgwLoss n m alpha
      (fun i k => C1 (σ.toFun i) (σ.toFun k))
      (fun j l => C2 (τ.toFun j) (τ.toFun l))
      (fun i j => M (σ.toFun i) (τ.toFun j))
      (fun i j => T (σ.toFun i) (τ.toFun j))
    = fgwLoss n m alpha C1 C2 M T := by
  unfold fgwLoss
  rw [transportCost_relabeling_invariant, gwLoss_relabeling_invariant]

theorem fgwLoss_lower_bound {n m : Nat}
    {alpha ot_star gw_star : Rat}
    (h0 : 0 ≤ alpha) (h1 : alpha ≤ 1)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat)
    (hot : ot_star ≤ transportCost n m T M)
    (hgw : gw_star ≤ gwLoss n m C1 C2 T) :
    (1 - alpha) * ot_star + alpha * gw_star ≤ fgwLoss n m alpha C1 C2 M T := by
  unfold fgwLoss
  have h1a : 0 ≤ 1 - alpha := rat_sub_nonneg_of_le h1
  exact rat_add_le_add
    (rat_mul_le_mul_of_nonneg_left h1a hot)
    (rat_mul_le_mul_of_nonneg_left h0 hgw)

theorem rat_fgw_affine_identity (a1 a2 lam L Q : Rat) :
    (1 - ((1 - lam) * a1 + lam * a2)) * L + ((1 - lam) * a1 + lam * a2) * Q =
    (1 - lam) * ((1 - a1) * L + a1 * Q) + lam * ((1 - a2) * L + a2 * Q) := by
  have h1 : 1 - ((1 - lam) * a1 + lam * a2) = (1 - lam) * (1 - a1) + lam * (1 - a2) := by
    have hsplit : (1 : Rat) = (1 - lam) * 1 + lam * 1 := by
      rw [Rat.mul_one, Rat.mul_one, Rat.sub_eq_add_neg, Rat.add_assoc,
          Rat.add_comm (-lam) lam, rat_add_neg_cancel, Rat.add_zero]
    have hL : (1 - lam) * 1 + -((1 - lam) * a1) = (1 - lam) * (1 - a1) := by
      rw [Rat.sub_eq_add_neg 1 a1, Rat.mul_add, Rat.mul_neg]
    have hR : lam * 1 + -(lam * a2) = lam * (1 - a2) := by
      rw [Rat.sub_eq_add_neg 1 a2, Rat.mul_add, Rat.mul_neg]
    calc
      1 - ((1 - lam) * a1 + lam * a2)
          = 1 + -((1 - lam) * a1 + lam * a2) := Rat.sub_eq_add_neg _ _
      _ = ((1 - lam) * 1 + lam * 1) + (-((1 - lam) * a1) + -(lam * a2)) := by
            rw [Rat.neg_add, ← hsplit]
      _ = (1 - lam) * 1 + (lam * 1 + (-((1 - lam) * a1) + -(lam * a2))) :=
            Rat.add_assoc _ _ _
      _ = (1 - lam) * 1 + ((lam * 1 + -((1 - lam) * a1)) + -(lam * a2)) := by
            rw [← Rat.add_assoc (lam * 1)]
      _ = (1 - lam) * 1 + ((-((1 - lam) * a1) + lam * 1) + -(lam * a2)) := by
            rw [Rat.add_comm (lam * 1) (-((1 - lam) * a1))]
      _ = (1 - lam) * 1 + (-((1 - lam) * a1) + (lam * 1 + -(lam * a2))) := by
            rw [Rat.add_assoc (-((1 - lam) * a1))]
      _ = ((1 - lam) * 1 + -((1 - lam) * a1)) + (lam * 1 + -(lam * a2)) := by
            rw [← Rat.add_assoc]
      _ = (1 - lam) * (1 - a1) + lam * (1 - a2) := by rw [hL, hR]
  rw [h1, Rat.add_mul, Rat.add_mul]
  rw [Rat.mul_add, Rat.mul_add]
  rw [Rat.mul_assoc, Rat.mul_assoc, Rat.mul_assoc, Rat.mul_assoc]
  rw [Rat.add_assoc ((1 - lam) * ((1 - a1) * L))]
  rw [Rat.add_assoc ((1 - lam) * ((1 - a1) * L))]
  congr 1
  rw [← Rat.add_assoc (lam * ((1 - a2) * L)), Rat.add_comm (lam * ((1 - a2) * L)) ((1 - lam) * (a1 * Q))]
  rw [Rat.add_assoc]

theorem fgwLoss_affine_alpha {n m : Nat}
    (a1 a2 lam : Rat)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat) :
    fgwLoss n m ((1 - lam) * a1 + lam * a2) C1 C2 M T =
    (1 - lam) * fgwLoss n m a1 C1 C2 M T + lam * fgwLoss n m a2 C1 C2 M T := by
  unfold fgwLoss
  exact rat_fgw_affine_identity a1 a2 lam (transportCost n m T M) (gwLoss n m C1 C2 T)

theorem fgwLoss_convex_alpha {n m : Nat}
    (a1 a2 lam : Rat)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat) :
    fgwLoss n m ((1 - lam) * a1 + lam * a2) C1 C2 M T ≤
    (1 - lam) * fgwLoss n m a1 C1 C2 M T + lam * fgwLoss n m a2 C1 C2 M T := by
  rw [fgwLoss_affine_alpha]
  exact Rat.le_refl

theorem rat_fgw_diff_identity (a1 a2 L Q : Rat) :
    ((1 - a2) * L + a2 * Q) - ((1 - a1) * L + a1 * Q) =
    (a2 - a1) * (Q - L) := by
  have h1 : (1 - a2) * L + a2 * Q = L + a2 * (Q - L) := by
    rw [Rat.sub_eq_add_neg 1 a2, Rat.add_mul, Rat.one_mul, Rat.neg_mul,
        Rat.add_assoc, Rat.sub_eq_add_neg Q L, Rat.mul_add, Rat.mul_neg,
        Rat.add_comm (-(a2 * L)) (a2 * Q)]
  have h2 : (1 - a1) * L + a1 * Q = L + a1 * (Q - L) := by
    rw [Rat.sub_eq_add_neg 1 a1, Rat.add_mul, Rat.one_mul, Rat.neg_mul,
        Rat.add_assoc, Rat.sub_eq_add_neg Q L, Rat.mul_add, Rat.mul_neg,
        Rat.add_comm (-(a1 * L)) (a1 * Q)]
  rw [h1, h2]
  rw [Rat.sub_eq_add_neg (L + a2 * (Q - L)), Rat.neg_add]
  rw [Rat.add_comm L (a2 * (Q - L)), Rat.add_assoc (a2 * (Q - L)) L]
  rw [← Rat.add_assoc L (-L), rat_add_neg_cancel, Rat.zero_add]
  rw [← Rat.neg_mul, ← Rat.add_mul, ← Rat.sub_eq_add_neg]

theorem fgwLoss_diff_alpha {n m : Nat}
    (a1 a2 : Rat)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat) :
    fgwLoss n m a2 C1 C2 M T - fgwLoss n m a1 C1 C2 M T =
    (a2 - a1) * (gwLoss n m C1 C2 T - transportCost n m T M) := by
  unfold fgwLoss
  exact rat_fgw_diff_identity a1 a2 (transportCost n m T M) (gwLoss n m C1 C2 T)

theorem fgwLoss_mono_alpha {n m : Nat}
    {a1 a2 : Rat} (ha : a1 ≤ a2)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat)
    (hLQ : transportCost n m T M ≤ gwLoss n m C1 C2 T) :
    fgwLoss n m a1 C1 C2 M T ≤ fgwLoss n m a2 C1 C2 M T := by
  apply rat_le_of_sub_nonneg
  rw [fgwLoss_diff_alpha]
  exact Rat.mul_nonneg (rat_sub_nonneg_of_le ha) (rat_sub_nonneg_of_le hLQ)

theorem fgwLoss_antitone_alpha {n m : Nat}
    {a1 a2 : Rat} (ha : a1 ≤ a2)
    (C1 : Fin n → Fin n → Rat) (C2 : Fin m → Fin m → Rat)
    (M T : Fin n → Fin m → Rat)
    (hQL : gwLoss n m C1 C2 T ≤ transportCost n m T M) :
    fgwLoss n m a2 C1 C2 M T ≤ fgwLoss n m a1 C1 C2 M T := by
  apply rat_le_of_sub_nonneg
  have hswap : fgwLoss n m a1 C1 C2 M T - fgwLoss n m a2 C1 C2 M T =
      (a2 - a1) * (transportCost n m T M - gwLoss n m C1 C2 T) := by
    rw [fgwLoss_diff_alpha]
    have h1 : a1 - a2 = -(a2 - a1) := by
      rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add, Rat.neg_neg, Rat.add_comm]
    have h2 : gwLoss n m C1 C2 T - transportCost n m T M =
        -(transportCost n m T M - gwLoss n m C1 C2 T) := by
      rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add, Rat.neg_neg, Rat.add_comm]
    rw [h1, h2, rat_neg_mul_neg]
  rw [hswap]
  exact Rat.mul_nonneg (rat_sub_nonneg_of_le ha) (rat_sub_nonneg_of_le hQL)

#print axioms plan_entry_nonneg
#print axioms transport_cost_nonneg
#print axioms sinkhorn_row_scale_conserves
#print axioms sinkhorn_col_scale_conserves
#print axioms total_mass_conservation
#print axioms sinkhornDiv_self
#print axioms sinkhornDiv_symm
#print axioms transportCost_transpose_symm
#print axioms gwLoss_relabeling_invariant
#print axioms gwLoss_nonneg
#print axioms fgwLoss_nonneg
#print axioms fgwLoss_alpha_zero
#print axioms fgwLoss_alpha_one
#print axioms fgwLoss_swap_symm
#print axioms fgwLoss_relabeling_invariant
#print axioms fgwLoss_lower_bound
#print axioms fgwLoss_affine_alpha
#print axioms fgwLoss_convex_alpha
#print axioms fgwLoss_mono_alpha
#print axioms fgwLoss_antitone_alpha

end ZotSoundness
