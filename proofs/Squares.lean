import Ideal

namespace SlotOpt.Squares
open Ideal Ideal.Laws

/-! A linear combination of variables and unexpanded squares. The exact operand
    is stored in each square. Ordering only helps completeness. Coefficients
    merge after structural equality, never just comparison of identifiers. -/
mutual
  inductive Form where
    | zero
    | term (base : Atom) (coeff : Int) (rest : Form)
    deriving DecidableEq

  inductive Atom where
    | var (i : Nat)
    | sq (base : Form)
    deriving DecidableEq
end

/- A total structural comparator also reducible inside Lean's kernel. -/
mutual
  def formCmp : Form → Form → Ordering
    | .zero, .zero => .eq
    | .zero, _ => .lt
    | _, .zero => .gt
    | .term a c p, .term b d q =>
      match atomCmp a b with
      | .eq => if c = d then formCmp p q else compare c d
      | other => other
  def atomCmp : Atom → Atom → Ordering
    | .var i, .var j => compare i j
    | .var _, .sq _ => .lt
    | .sq _, .var _ => .gt
    | .sq p, .sq q => formCmp p q
end

def insert (a : Atom) (c : Int) : Form → Form
  | .zero => .term a c .zero
  | .term b d t =>
    if a = b then
      if c+d = 0 then t else .term b (c+d) t
    else if atomCmp a b == .lt then .term a c (.term b d t)
    else .term b d (insert a c t)

def add : Form → Form → Form
  | .zero, q => q
  | .term a c t, q => insert a c (add t q)

def scale (k : Int) : Form → Form
  | .zero => .zero
  | .term a c t => if k = 0 then .zero else .term a (k*c) (scale k t)

def square : Form → Form
  | .zero => .zero
  | p => .term (.sq p) 1 .zero

def form : Algebra Form where
  z := .zero
  var i := .term (.var i) 1 .zero
  sum := add
  byInt := scale
  sq := square

variable {R : Type} [Zero R] [OfNat R 1] [Add R] [Mul R] [Laws R]
variable (x : Nat → R)

mutual
  def eval : Form → R
    | .zero => 0
    | .term a c p => coeff c * atom a + eval p
  def atom : Atom → R
    | .var i => x i
    | .sq p => eval p * eval p
end

theorem insert_sound (a : Atom) (c : Int) (p : Form) :
    eval x (insert a c p) = coeff c * atom x a + eval x p := by
  match p with
  | .zero => rfl
  | .term b d t =>
    rw [insert, eval]
    split
    · next eq =>
      subst b
      rw [← aa, ← rd, ← coeff_add]
      split
      · next hz => rw [hz, coeff_zero, zm, za]
      · rfl
    · split
      · rfl
      · rw [eval, insert_sound a c t, ← aa, ac (coeff d * atom x b), aa]

theorem add_sound (p q : Form) : eval x (add p q) = eval x p + eval x q := by
  match p with
  | .zero => simp only [add, eval, za]
  | .term a c t =>
    rw [add, insert_sound, add_sound t q, eval, aa]

theorem scale_sound (n : Int) (p : Form) : eval x (scale n p) = coeff n * eval x p := by
  match p with
  | .zero => simp only [scale, eval, mz]
  | .term a c t =>
    rw [scale]
    split
    · next hz => rw [hz, coeff_zero, zm, eval]
    · rw [eval, scale_sound n t, eval, ld, coeff_mul, ma]

theorem square_sound (p : Form) : eval x (square p) = eval x p * eval x p := by
  cases p <;> simp only [square, eval, atom, om, coeff_one, az, zm]

theorem interprets : Interprets form (eval x) x := by
  refine ⟨rfl, ?_, add_sound x, scale_sound x, square_sound x⟩
  intro i
  change eval x (.term (.var i) 1 .zero) = x i
  simp only [eval, atom, coeff_one, om, az]

def judge (p q : Circuit) (limit : Nat) : Result :=
  if p.ops.length + q.ops.length > limit then .unknown
  else if valid p && valid q then
    if run form p = run form q then .accept else .unequalForms
  else .invalid

theorem sound (p q : Circuit) (limit : Nat) (h : judge p q limit = .accept) :
    run (concrete x) p = run (concrete x) q := by
  unfold judge at h
  split at h
  · contradiction
  · split at h
    · split at h
      · next eq =>
        rw [← interpret_run (interprets x) p, ← interpret_run (interprets x) q, eq]
      · contradiction
    · contradiction

/-- Full expansion is tried only on a well-formed structural disagreement. -/
def fallback (p q : Circuit) (budget : Nat) : Result :=
  match judge p q budget with
  | .unequalForms => Ideal.judge p q budget
  | other => other

theorem fallback_sound (p q : Circuit) (limit : Nat)
    (h : fallback p q limit = .accept) :
    run (concrete x) p = run (concrete x) q := by
  unfold fallback at h
  cases hs : judge p q limit <;> rw [hs] at h
  · exact sound x p q limit hs
  · exact judge_sound p q limit h x
  · contradiction
  · contradiction

end SlotOpt.Squares
