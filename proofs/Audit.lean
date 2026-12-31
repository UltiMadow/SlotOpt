import Ideal
open SlotOpt.Ideal
#print axioms judge_sound
#print axioms compose
#print axioms transport

def input : Circuit := ⟨[some 0, some 1], [], [(0,[some 0,some 1])]⟩
def twin : Circuit := {input with ops := [.rot 0 1 2, .rot 1 1 2], outputs := [(2,[some 0,some 1])]}
example : judge input twin 2 = .accept := by decide
example : judge input twin 1 = .unknown := by decide
example : judge input {twin with outputs := [(1,[some 0,some 1])]} 2 = .unequalForms := by decide
example (x : Nat → Int) : run (concrete x) input = run (concrete x) twin :=
  judge_sound input twin 2 (by decide) x

/-- A fixed model of the mixed-axis computation and the extracted server.
    The mapping from MLIR is a reviewed input, not a theorem about its parser. -/
def axes : Circuit :=
  let rows := (List.range 4).map fun i => (List.range 16).map fun j =>
    (if j%4 = i then (1 : Int) else 0) + (if j/4 = i then 1 else 0)
  ⟨(List.range 16).map some, [.lin 0 1 rows], [(1,(List.range 4).map some)]⟩

def doubled : Circuit :=
  ⟨(List.range 16).map some,
    [.rot 0 1 16, .add 0 1 16, .rot 2 2 16, .add 2 3 16, .add 4 4 16],
    [(5,(List.range 4).map some)]⟩

def impulse (i : Nat) : Int := if i = 1 then 1 else 0

set_option maxHeartbeats 2000000 in
theorem mixed_axes_witness :
    run (concrete impulse) axes = [[1,1,0,0]] ∧
    run (concrete impulse) doubled = [[2,2,0,0]] := by decide

#print axioms mixed_axes_witness
