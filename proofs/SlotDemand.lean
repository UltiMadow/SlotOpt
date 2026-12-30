import Std

/-! Finite slot demand for a straight-line register machine. Register names can
    be shared by arbitrarily many consumers. No assumptions about CKKS. -/
namespace SlotOpt
variable {w : Nat} {α : Type}

abbrev State (w : Nat) (α : Type) := Nat → Fin w → α
abbrev Need (w : Nat) := Nat → Fin w → Prop

def Agree (D : Need w) (s t : State w α) : Prop :=
  ∀ r i, D r i → s r i = t r i

inductive Op (w : Nat) (α : Type) where
  | rot (a k : Nat)
  | add (a b : Nat)
  | square (a : Nat)
  | scale (a : Nat) (c : Fin w → α)
  | mask (a : Nat) (m : Fin w → Bool)

structure Instr (w : Nat) (α : Type) where
  dst : Nat
  op : Op w α

def shift (i : Fin w) (k : Nat) : Fin w :=
  ⟨(i.val + k) % w, Nat.mod_lt _ (Nat.zero_lt_of_lt i.isLt)⟩

variable [Zero α] [Add α] [Mul α]

def eval (s : State w α) (i : Fin w) : Op w α → α
  | .rot a k => s a (shift i k)
  | .add a b => s a i + s b i
  | .square a => s a i * s a i
  | .scale a c => s a i * c i
  | .mask a m => if m i then s a i else 0

def write (s : State w α) (d : Nat) (v : Fin w → α) : State w α :=
  fun r i => if r = d then v i else s r i

def step (c : Instr w α) (s : State w α) : State w α :=
  write s c.dst (fun i => eval s i c.op)

def run : List (Instr w α) → State w α → State w α
  | [], s => s
  | c :: cs, s => run cs (step c s)

def dep (i : Fin w) (r : Nat) (j : Fin w) : Op w α → Prop
  | .rot a k => r = a ∧ j = shift i k
  | .add a b => (r = a ∨ r = b) ∧ j = i
  | .square a => r = a ∧ j = i
  | .scale a c => c i ≠ 0 ∧ r = a ∧ j = i
  | .mask a m => m i = true ∧ r = a ∧ j = i

-- Old uses of other registers survive. New uses are unioned, never counted twice.
def pull (c : Instr w α) (D : Need w) : Need w :=
  fun r j => (r ≠ c.dst ∧ D r j) ∨ ∃ i, D c.dst i ∧ dep i r j c.op

def back : List (Instr w α) → Need w → Need w
  | [], D => D
  | c :: cs, D => pull c (back cs D)

-- The only algebraic law used by scale is right absorption by zero.
theorem eval_eq (hz : ∀ x : α, x * 0 = 0) (o : Op w α) (i : Fin w)
    (s t : State w α) (h : ∀ r j, dep i r j o → s r j = t r j) :
    eval s i o = eval t i o := by
  cases o with
  | rot a k => exact h a (shift i k) ⟨rfl, rfl⟩
  | add a b =>
    simp only [eval, h a i ⟨Or.inl rfl, rfl⟩, h b i ⟨Or.inr rfl, rfl⟩]
  | square a => simp only [eval, h a i ⟨rfl, rfl⟩]
  | scale a c =>
    by_cases z : c i = 0
    · simp only [eval, z, hz]
    · simp only [eval, h a i ⟨z, rfl, rfl⟩]
  | mask a m =>
    by_cases live : m i = true
    · simp [eval, live, h a i ⟨live, rfl, rfl⟩]
    · simp [eval, live]

theorem step_sound (hz : ∀ x : α, x * 0 = 0) (c : Instr w α)
    (D : Need w) (s t : State w α) (h : Agree (pull c D) s t) :
    Agree D (step c s) (step c t) := by
  intro r j needed
  by_cases same : r = c.dst
  · subst r
    simp only [step, write, if_pos rfl]
    exact eval_eq hz c.op j s t (fun a k uses => h a k (.inr ⟨j, needed, uses⟩))
  · simp only [step, write, if_neg same]
    exact h r j (.inl ⟨same, needed⟩)

theorem demand_sound (hz : ∀ x : α, x * 0 = 0) (p : List (Instr w α))
    (D : Need w) (s t : State w α) (h : Agree (back p D) s t) :
    Agree D (run p s) (run p t) := by
  induction p generalizing s t with
  | nil => exact h
  | cons c cs ih =>
    exact ih _ _ (step_sound hz c (back cs D) s t h)

def bypass (d a r : Nat) := if r = d then a else r

def redirect (f : Nat → Nat) : Op w α → Op w α
  | .rot a k => .rot (f a) k
  | .add a b => .add (f a) (f b)
  | .square a => .square (f a)
  | .scale a c => .scale (f a) c
  | .mask a m => .mask (f a) m

def rewire (f : Nat → Nat) (c : Instr w α) : Instr w α :=
  ⟨c.dst, redirect f c.op⟩

theorem redirect_eval (s : State w α) (f : Nat → Nat) (o : Op w α) (i : Fin w) :
    eval (fun r => s (f r)) i o = eval s i (redirect f o) := by
  cases o <;> rfl

-- A suffix of an SSA graph cannot overwrite the removed register or its input.
theorem rewire_run (p : List (Instr w α)) (d a : Nat) (s : State w α)
    (fresh : ∀ c ∈ p, c.dst ≠ d ∧ c.dst ≠ a) :
    run p (fun r => s (bypass d a r)) =
      fun r => run (p.map (rewire (bypass d a))) s (bypass d a r) := by
  induction p generalizing s with
  | nil => rfl
  | cons c cs ih =>
    have hc := fresh c (by simp)
    have one : step c (fun r => s (bypass d a r)) =
        fun r => step (rewire (bypass d a) c) s (bypass d a r) := by
      funext r i
      have eq : bypass d a r = c.dst ↔ r = c.dst := by
        by_cases hd : r = d
        · simp [bypass, hd, Ne.symm hc.1, Ne.symm hc.2]
        · simp [bypass, hd]
      simp only [step, write, rewire, eq, redirect_eval]
    simp only [run, List.map_cons, one]
    exact ih _ (fun c' mem => fresh c' (List.mem_cons_of_mem _ mem))

-- 's' is the state after an arbitrary prefix. Bypass reads in the suffix
-- and in the observation itself. The unneeded register is no longer written.
theorem erase_mask (hz : ∀ x : α, x * 0 = 0) (q : List (Instr w α))
    (D : Need w) (s : State w α) (d a : Nat) (m : Fin w → Bool)
    (fresh : ∀ c ∈ q, c.dst ≠ d ∧ c.dst ≠ a)
    (keep : ∀ i, back q D d i → m i = true) :
    Agree D (run (⟨d, .mask a m⟩ :: q) s)
      (fun r => run (q.map (rewire (bypass d a))) s (bypass d a r)) := by
  rw [← rewire_run q d a s fresh]
  apply demand_sound hz q D (step ⟨d, .mask a m⟩ s)
  intro r i h
  by_cases eq : r = d
  · subst r
    simp [step, write, eval, bypass, keep i h]
  · simp [step, write, bypass, eq]

-- The changed-order fork, before removing r5. The observable Y and Z
-- registers demand *all* 64 slots, including padding.
section Fork
def forkSuffix (α : Type) : List (Instr 64 α) :=
  [⟨6, .rot 5 8⟩, ⟨7, .add 6 5⟩, ⟨8, .rot 7 4⟩, ⟨9, .add 8 7⟩,
   ⟨10, .rot 9 16⟩, ⟨11, .add 10 9⟩,
   ⟨12, .mask 11 (fun i => decide (i.val = 0 ∨ i.val = 32))⟩,
   ⟨13, .rot 11 32⟩, ⟨14, .add 11 13⟩,
   ⟨15, .mask 14 (fun i => decide (i.val = 0))⟩]

def publicFork : Need 64 := fun r _ => r = 12 ∨ r = 15
def aligned : Need 64 := fun r i => publicFork r i ∨ i.val % 4 = 0

omit [Add α] [Mul α] in
theorem fork_edge (c : Instr 64 α) (mem : c ∈ forkSuffix α)
    (i : Fin 64) (r : Nat) (j : Fin 64)
    (live : aligned c.dst i) (edge : dep i r j c.op) : aligned r j := by
  simp only [forkSuffix, List.mem_cons, List.not_mem_nil, or_false] at mem
  rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    right
    simp [aligned, publicFork, dep, shift] at live edge
    obtain ⟨_, hj⟩ := edge
    simp_all [shift] <;> omega

omit [Add α] [Mul α] in
theorem fork_aligned (q : List (Instr 64 α)) (sub : ∀ c ∈ q, c ∈ forkSuffix α)
    (r : Nat) (j : Fin 64) (h : back q publicFork r j) : aligned r j := by
  induction q generalizing r j with
  | nil => exact .inl h
  | cons c cs ih =>
    have incl := fun x hx => sub x (List.mem_cons_of_mem c hx)
    change pull c (back cs publicFork) r j at h
    rcases h with ⟨_, old⟩ | ⟨i, live, edge⟩
    · exact ih incl r j old
    · exact fork_edge c (sub c (by simp)) i r j (ih incl _ _ live) edge

theorem fork_erasure (hz : ∀ x : α, x * 0 = 0) (s : State 64 α) :
    Agree publicFork
      (run (⟨5, .mask 4 (fun i => decide (i.val % 4 = 0))⟩ :: forkSuffix α) s)
      (fun r => run ((forkSuffix α).map (rewire (bypass 5 4))) s (bypass 5 4 r)) := by
  apply erase_mask hz
  · intro c hc
    simp only [forkSuffix, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp
  · intro i hi
    have h := fork_aligned (forkSuffix α) (fun _ mem => mem) 5 i hi
    simpa [aligned, publicFork] using h
end Fork

#print axioms SlotOpt.fork_erasure

#print axioms SlotOpt.demand_sound
#print axioms SlotOpt.erase_mask
end SlotOpt
