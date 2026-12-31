import Std

/-! Ideal single-ciphertext semantics. No assumptions about a numerical backend. -/
namespace SlotOpt.Absorption

abbrev Vec (w : Nat) (α : Type) := Fin w → α

def move {w : Nat} (i : Fin w) (k : Nat) : Fin w :=
  ⟨(i.val + k) % w, Nat.mod_lt _ (Nat.zero_lt_of_lt i.isLt)⟩

variable {w : Nat} {α : Type}

theorem move_add (i : Fin w) (a b : Nat) :
    move (move i a) b = move i (a + b) := by
  apply Fin.ext
  simp only [move, Nat.mod_add_mod, Nat.add_assoc]

/-- Removing a complete period is valid only with a corresponding input equality. -/
theorem reduceShift (x : Vec w α) (p : Nat)
    (periodic : ∀ i, x (move i p) = x i) (i : Fin w) (k : Nat) :
    x (move i k) = x (move i (k % p)) := by
  have many : ∀ q n : Nat, x (move i (q + p*n)) = x (move i q) := by
    intro q n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Nat.mul_succ, ← Nat.add_assoc, ← move_add, periodic, ih]
  exact (congrArg (fun j => x (move i j)) (Nat.mod_add_div k p).symm).trans
    (many (k % p) (k / p))

structure Term (w : Nat) (α : Type) where
  shift : Nat
  coeff : Vec w α

variable [Zero α] [Add α] [Mul α]

/-- Only these three scalar laws are used to distribute a weight. -/
structure Laws (α : Type) [Zero α] [Add α] [Mul α] : Prop where
  zero : ∀ a : α, a * 0 = 0
  dist : ∀ a b c : α, a * (b + c) = a * b + a * c
  assoc : ∀ a b c : α, a * (b * c) = a * b * c

def eval (x : Vec w α) (ts : List (Term w α)) (i : Fin w) : α :=
  ts.foldr (fun t a => t.coeff i * x (move i t.shift) + a) 0

def fused (d m : Term w α) : Term w α :=
  ⟨d.shift + m.shift, fun i => d.coeff i * m.coeff (move i d.shift)⟩

theorem distribute (laws : Laws α) (x : Vec w α) (ms : List (Term w α))
    (d : Term w α) (i : Fin w) :
    d.coeff i * eval x ms (move i d.shift) = eval x (ms.map (fused d)) i := by
  induction ms with
  | nil => exact laws.zero _
  | cons m ms ih =>
    simp only [eval, List.foldr_cons, List.map_cons, fused] at ih ⊢
    rw [laws.dist, laws.assoc, move_add, ih]

def expanded (x : Vec w α) (ms ds : List (Term w α)) (i : Fin w) : α :=
  ds.foldr (fun d a => eval x (ms.map (fused d)) i + a) 0

theorem consumer (laws : Laws α) (x : Vec w α) (ms ds : List (Term w α)) :
    eval (eval x ms) ds = expanded x ms ds := by
  funext i
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    change d.coeff i * eval x ms (move i d.shift) + eval (eval x ms) ds i =
      eval x (ms.map (fused d)) i + expanded x ms ds i
    rw [distribute laws, ih]

def reduce (p : Nat) (t : Term w α) : Term w α := { t with shift := t.shift % p }

theorem reduceList (x : Vec w α) (p : Nat) (periodic : ∀ i, x (move i p) = x i)
    (ts : List (Term w α)) : eval x ts = eval x (ts.map (reduce p)) := by
  funext i
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    change t.coeff i * x (move i t.shift) + eval x ts i =
      t.coeff i * x (move i (t.shift % p)) + eval x (ts.map (reduce p)) i
    rw [reduceShift x p periodic i t.shift, ih]

/-- A downstream function may consume the ordered reads and the original
    conversion itself, including exposing it in one or more public results. -/
theorem selective {ι β : Type} (laws : Laws α) (x : Vec w α)
    (ms : List (Term w α)) (ds : ι → List (Term w α)) (pick : ι → Bool)
    (suffix : Vec w α → (ι → Vec w α) → β) :
    suffix (eval x ms) (fun j => if pick j then expanded x ms (ds j)
                        else eval (eval x ms) (ds j)) =
    suffix (eval x ms) (fun j => eval (eval x ms) (ds j)) := by
  apply congrArg (suffix (eval x ms))
  funext j
  simp only [consumer laws x ms (ds j), ite_self]

def four (a b c d : Int) : Vec 4 Int :=
  fun i => match i.val with
  | 0 => a
  | 1 => b
  | 2 => c
  | _ => d

def xs : Vec 4 Int := four 2 7 2 7
def masks : List (Term 4 Int) :=
  [⟨0, four 1 1 0 0⟩, ⟨1, four 0 0 1 1⟩]
def readout : List (Term 4 Int) := [⟨1, four 2 3 5 7⟩]

example : ∀ i, expanded xs masks readout i = four 14 21 10 14 i := by
  decide
example : eval (eval xs masks) readout = expanded xs masks readout :=
  consumer ⟨Int.mul_zero, Int.mul_add, fun a b c => (Int.mul_assoc a b c).symm⟩ _ _ _

#print axioms distribute
#print axioms consumer
#print axioms reduceList
#print axioms selective
end SlotOpt.Absorption
