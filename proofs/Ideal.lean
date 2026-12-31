import Std
import Lean.Data.Json

/-! Ideal arithmetic only. Ordered variable words need no commutativity of
multiplication. Equal words are collected, with central integer coefficients. -/
namespace SlotOpt.Ideal

abbrev Word := List Nat
abbrev Term := Word × Int
abbrev Poly := List Term

def insertTerm (t : Term) : Poly → Poly
  | [] => [t]
  | u :: us =>
    if t.1 = u.1 then
      if t.2 + u.2 = 0 then us else (t.1, t.2 + u.2) :: us
    else if t.1 < u.1 then t :: u :: us else u :: insertTerm t us

def plus : Poly → Poly → Poly
  | [], q => q
  | t :: ts, q => insertTerm t (plus ts q)

def scale (n : Int) (p : Poly) : Poly :=
  if n = 0 then [] else p.map fun t => (t.1, n * t.2)

def left (t : Term) (p : Poly) : Poly :=
  p.map fun u => (t.1 ++ u.1, t.2 * u.2)

def times : Poly → Poly → Poly
  | [], _ => []
  | t :: ts, q => plus (left t q) (times ts q)

/-- Explicit laws keep ideal semantics independent of floating point. -/
class Laws (R : Type) [Zero R] [OfNat R 1] [Add R] [Mul R] where
  coeff : Int → R
  coeff_zero : coeff 0 = 0
  coeff_one : coeff 1 = 1
  coeff_add : ∀ m n, coeff (m + n) = coeff m + coeff n
  coeff_mul : ∀ m n, coeff (m * n) = coeff m * coeff n
  central : ∀ n (x : R), x * coeff n = coeff n * x
  az : ∀ x : R, x + 0 = x
  za : ∀ x : R, 0 + x = x
  aa : ∀ x y z : R, x + y + z = x + (y + z)
  ac : ∀ x y : R, x + y = y + x
  mz : ∀ x : R, x * 0 = 0
  zm : ∀ x : R, 0 * x = 0
  mo : ∀ x : R, x * 1 = x
  om : ∀ x : R, 1 * x = x
  ma : ∀ x y z : R, x * y * z = x * (y * z)
  ld : ∀ x y z : R, x * (y + z) = x*y + x*z
  rd : ∀ x y z : R, (x + y) * z = x*z + y*z

instance : Laws Int where
  coeff := id
  coeff_zero := rfl
  coeff_one := rfl
  coeff_add _ _ := rfl
  coeff_mul _ _ := rfl
  central n x := Int.mul_comm x n
  az := Int.add_zero
  za := Int.zero_add
  aa := Int.add_assoc
  ac := Int.add_comm
  mz := Int.mul_zero
  zm := Int.zero_mul
  mo := Int.mul_one
  om := Int.one_mul
  ma := Int.mul_assoc
  ld := Int.mul_add
  rd := Int.add_mul

section Eval
variable {R : Type} [Zero R] [OfNat R 1] [Add R] [Mul R] [Laws R]
open Laws
variable (x : Nat → R)

def word : Word → R
  | [] => 1
  | i :: is => x i * word is

def val (t : Term) : R := coeff t.2 * word x t.1

def value : Poly → R
  | [] => 0
  | t :: ts => val x t + value ts

theorem insert_sound (t : Term) (p : Poly) :
    value x (insertTerm t p) = val x t + value x p := by
  induction p with
  | nil => rfl
  | cons u us ih =>
    simp only [insertTerm]
    split
    · next eq =>
        have h : val x t + val x u = coeff (t.2 + u.2) * word x t.1 := by
          simp only [val, coeff_add, rd, eq]
        rw [value, ← aa, h]
        split
        · next zero => rw [zero, coeff_zero, zm, za]
        · rfl
    · split
      · rfl
      · rw [value, ih, value, ← aa, ac (val x u), aa]

theorem plus_sound (p q : Poly) :
    value x (plus p q) = value x p + value x q := by
  induction p with
  | nil => simp only [plus, value, za]
  | cons t ts ih => rw [plus, insert_sound, ih, value, aa]

theorem scale_sound (n : Int) (p : Poly) :
    value x (scale n p) = coeff n * value x p := by
  unfold scale
  split
  · next h => rw [h, coeff_zero, zm, value]
  · induction p with
    | nil => simp only [List.map_nil, value, mz]
    | cons t ts ih =>
      rw [List.map_cons, value, ih, value, ld]
      simp only [val, coeff_mul, ma]

theorem word_append (a b : Word) :
    word x (a ++ b) = word x a * word x b := by
  induction a with
  | nil => simp only [List.nil_append, word, om]
  | cons a as ih => simp only [List.cons_append, word, ih, ma]

theorem left_sound (t : Term) (p : Poly) :
    value x (left t p) = val x t * value x p := by
  unfold left
  induction p with
  | nil => simp only [List.map_nil, value, mz]
  | cons u us ih =>
    rw [List.map_cons, value, ih, value, ld]
    simp only [val, coeff_mul, word_append, ma]
    rw [← ma (word x t.1) (coeff u.2), central, ma]

theorem times_sound (p q : Poly) :
    value x (times p q) = value x p * value x q := by
  induction p with
  | nil => simp only [times, value, zm]
  | cons t ts ih => rw [times, plus_sound, left_sound, ih, value, rd]
end Eval

/-- Physical SIMD gates and source matrix rows share the same value domain.
    Linear rows use feature-major, batch-minor indexing. -/
inductive Gate where
  | rot (a k width : Nat)
  | add (a b width : Nat)
  | square (a width : Nat)
  | pt (a : Nat) (weights : List Int)
  | lin (a batch : Nat) (matrix : List (List Int))
  deriving Lean.FromJson, Lean.ToJson

structure Circuit where
  inputs : List (Option Nat)
  ops : List Gate
  outputs : List (Nat × List (Option Nat))
  deriving Lean.FromJson, Lean.ToJson

structure Algebra (A : Type) where
  z : A
  var : Nat → A
  sum : A → A → A
  byInt : Int → A → A
  sq : A → A

abbrev Memory (A : Type) := List (List A)

def read {A : Type} (a : Algebra A) (m : Memory A) (r i : Nat) : A :=
  ((m[r]?).getD [])[i]?.getD a.z

def dot {A : Type} (a : Algebra A) (row : List Int) (atCol : Nat → A) (j : Nat) : A :=
  match row with
  | [] => a.z
  | c :: cs => a.sum (a.byInt c (atCol j)) (dot a cs atCol (j+1))

def gate {A : Type} (a : Algebra A) (m : Memory A) : Gate → List A
  | .rot r k w => (List.range w).map fun i => read a m r ((i+k)%w)
  | .add r s w => (List.range w).map fun i => a.sum (read a m r i) (read a m s i)
  | .square r w => (List.range w).map fun i => a.sq (read a m r i)
  | .pt r ws => (List.range ws.length).map fun i => a.byInt (ws[i]?.getD 0) (read a m r i)
  | .lin r b mat => (List.range (mat.length*b)).map fun i =>
    dot a (mat[i/b]?.getD []) (fun j => read a m r (j*b+i%b)) 0

def execute {A : Type} (a : Algebra A) : List Gate → Memory A → Memory A
  | [], m => m
  | g :: gs, m => execute a gs (m ++ [gate a m g])

def run {A : Type} (a : Algebra A) (p : Circuit) : List (List A) :=
  let initial := p.inputs.map fun i => (i.map a.var).getD a.z
  let m := execute a p.ops [initial]
  p.outputs.map fun o => o.2.map fun i => (i.map (read a m o.1)).getD a.z

def symbolic : Algebra Poly where
  z := []
  var i := [([i],1)]
  sum := plus
  byInt := scale
  sq p := times p p

variable {R : Type} [Zero R] [OfNat R 1] [Add R] [Mul R] [Laws R]
open Laws

def concrete (x : Nat → R) : Algebra R where
  z := 0
  var := x
  sum := (· + ·)
  byInt n v := coeff n * v
  sq v := v*v

/-- Both representations prove these five rules once. Shared DAG induction below
    is independent of the choice of symbolic normal form. -/
structure Interprets {A : Type} (alg : Algebra A) (ev : A → R) (x : Nat → R) : Prop where
  zero : ev alg.z = 0
  input : ∀ i, ev (alg.var i) = x i
  add : ∀ p q, ev (alg.sum p q) = ev p + ev q
  scale : ∀ k p, ev (alg.byInt k p) = coeff k * ev p
  square : ∀ p, ev (alg.sq p) = ev p * ev p

section Generic
variable {A : Type} {alg : Algebra A} {ev : A → R} {x : Nat → R}
variable (h : Interprets alg ev x)
include h

def mapped (v : A → R) (m : Memory A) : Memory R := m.map (List.map v)

theorem read_sound (m : Memory A) (r i : Nat) :
    ev (read alg m r i) = read (concrete x) (mapped ev m) r i := by
  simp only [read, mapped, List.getElem?_map]
  cases m[r]? with
  | none => exact h.zero
  | some row =>
    change ev (row[i]?.getD alg.z) = ((row.map ev)[i]?).getD 0
    rw [List.getElem?_map]
    cases row[i]? with
    | none => exact h.zero
    | some => rfl

theorem dot_sound (row : List Int) (f : Nat → A) (j : Nat) :
    ev (dot alg row f j) = dot (concrete x) row (fun k => ev (f k)) j := by
  induction row generalizing j with
  | nil => exact h.zero
  | cons c cs ih =>
    rw [dot, dot, h.add, h.scale, ih]
    rfl

theorem gate_sound (m : Memory A) (g : Gate) :
    (gate alg m g).map ev = gate (concrete x) (mapped ev m) g := by
  cases g <;> simp only [gate, List.map_map, Function.comp_def] <;>
    apply List.map_congr_left <;> intro i _
  · apply read_sound h
  · rw [h.add, read_sound h, read_sound h]
    rfl
  · rw [h.square, read_sound h]
    rfl
  · rw [h.scale, read_sound h]
    rfl
  · rw [dot_sound h]
    simp only [read_sound h]

theorem dag_sound (ops : List Gate) (m : Memory A) :
    mapped ev (execute alg ops m) = execute (concrete x) ops (mapped ev m) := by
  induction ops generalizing m with
  | nil => rfl
  | cons g gs ih =>
    rw [execute, execute, ih]
    simp only [mapped, List.map_append, List.map_cons, List.map_nil, gate_sound h]

theorem interpret_run (p : Circuit) :
    mapped ev (run alg p) = run (concrete x) p := by
  have init : mapped ev [p.inputs.map fun i => (i.map alg.var).getD alg.z] =
      [p.inputs.map fun i => (i.map (concrete x).var).getD (concrete x).z] := by
    simp only [mapped, List.map_cons, List.map_nil, List.map_map, Function.comp_def]
    congr 1
    apply List.map_congr_left
    intro i _
    cases i with
    | none => exact h.zero
    | some j => exact h.input j
  unfold run
  simp only [mapped, List.map_map, Function.comp_def]
  apply List.map_congr_left
  intro out _
  apply List.map_congr_left
  intro i _
  cases i with
  | none => exact h.zero
  | some j =>
    dsimp only [Option.map, Option.getD]
    rw [read_sound h, dag_sound h]
    exact congrArg (fun m => read (concrete x) (execute (concrete x) p.ops m) out.1 j) init
end Generic

theorem run_sound (x : Nat → R) (p : Circuit) :
    mapped (value x) (run symbolic p) = run (concrete x) p := by
  apply interpret_run (alg := symbolic)
  exact ⟨rfl, fun i => by
    change value x [([i],1)] = x i
    simp only [value, val, word, coeff_one, om, mo, az],
    plus_sound x, scale_sound x, fun p => times_sound x p p⟩

def check (p q : Circuit) : Bool := decide (run symbolic p = run symbolic q)

theorem validation_sound (p q : Circuit) (accepted : check p q = true)
    (x : Nat → R) : run (concrete x) p = run (concrete x) q := by
  have eq : run symbolic p = run symbolic q := of_decide_eq_true accepted
  rw [← run_sound, ← run_sound x q, eq]

/-- Reordering is checked on the actual dependencies. A total per-register
    equality needs no assumption that the numeric register names are identical. -/
def rename (f : Nat → Nat) : Gate → Gate
  | .rot r k w => .rot (f r) k w
  | .add r s w => .add (f r) (f s) w
  | .square r w => .square (f r) w
  | .pt r v => .pt (f r) v
  | .lin r b v => .lin (f r) b v

def earlier (r : Nat) : Gate → Prop
  | .add i j _ => i < r ∧ j < r
  | .rot i _ _ | .square i _ | .pt i _ | .lin i _ _ => i < r

theorem gate_rename {A : Type} (a : Algebra A) (f : Nat → Nat)
    (m n : Memory A) (r : Nat) (g : Gate) (ok : earlier r g)
    (prev : ∀ i, i < r → read a m i = read a n (f i)) :
    gate a m g = gate a n (rename f g) := by
  cases g with
  | add i j w => simp only [gate, rename, prev i ok.1, prev j ok.2]
  | rot i k w | square i w | pt i v | lin i b mat =>
    simp only [gate, rename, prev i ok]

/-- The two stores satisfy the old and transported dataflow equations.
    This includes shared registers and any number of observed uses. -/
theorem transport {A : Type} (a : Algebra A) (f : Nat → Nat)
    (m n : Memory A) (last : Nat) (code : Nat → Gate)
    (input : read a m 0 = read a n (f 0))
    (step : ∀ r, 0 < r → r ≤ last →
      earlier r (code r) ∧ m[r]? = some (gate a m (code r)) ∧
      n[f r]? = some (gate a n (rename f (code r)))) :
    ∀ i, i ≤ last → read a m i = read a n (f i) := by
  intro i
  induction i using Nat.strongRecOn with
  | ind i ih =>
    intro hi
    by_cases h : i = 0
    · subst i
      exact input
    obtain ⟨ok,old,new⟩ := step i (Nat.pos_of_ne_zero h) hi
    have eq := gate_rename a f m n i (code i) ok
      (fun j hj => ih j hj (Nat.le_trans (Nat.le_of_lt hj) hi))
    funext s
    simp only [read, old, new, eq]

/-- Reject malformed shapes instead of relying on the interpreter's zero defaults. -/
def shape (sizes : List Nat) : Gate → Option Nat
  | .rot r k w => if sizes[r]? = some w ∧ 0 < k ∧ k < w then some w else none
  | .add r s w =>
    if sizes[r]? = some w ∧ sizes[s]? = some w then some w else none
  | .square r w => if sizes[r]? = some w then some w else none
  | .pt r v => if sizes[r]? = some v.length then some v.length else none
  | .lin r b mat =>
    if b > 0 && !mat.isEmpty && mat.all (fun row => sizes[r]? == some (row.length*b))
    then some (mat.length*b) else none

def valid (p : Circuit) : Bool := Id.run do
  if p.inputs.isEmpty || p.outputs.isEmpty then return false
  let mut sizes := [p.inputs.length]
  for g in p.ops do
    let some n := shape sizes g | return false
    sizes := sizes ++ [n]
  for (r,slots) in p.outputs do
    let some n := sizes[r]? | return false
    if slots.isEmpty || !(slots.all fun j => (j.getD 0) < n) then return false
  return true

inductive Result where
  | accept | unequalForms | invalid | unknown
  deriving BEq, Repr, DecidableEq

def judge (p q : Circuit) (gateLimit : Nat) : Result :=
  if p.ops.length + q.ops.length > gateLimit then .unknown
  else if valid p && valid q then
    if check p q then .accept else .unequalForms
  else .invalid

theorem judge_sound (p q : Circuit) (budget : Nat) (h : judge p q budget = .accept)
    (x : Nat → R) : run (concrete x) p = run (concrete x) q := by
  unfold judge at h
  split at h
  · contradiction
  · split at h
    · split at h
      · next yes => exact validation_sound p q yes x
      · contradiction
    · contradiction

theorem compose (p middle q : Circuit) (b : Nat)
    (h : judge p middle b = .accept) (k : judge middle q b = .accept)
    (x : Nat → R) : run (concrete x) p = run (concrete x) q :=
  (judge_sound p middle b h x).trans (judge_sound middle q b k x)

end SlotOpt.Ideal
