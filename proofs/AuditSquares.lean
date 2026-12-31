import Squares
open SlotOpt SlotOpt.Ideal

#print axioms Squares.sound
#print axioms Squares.fallback_sound

def pair : Circuit := ⟨[some 0,some 1], [.lin 0 1 [[1,1],[1,-1]], .square 1 2,
                                           .lin 2 1 [[1,1]]], [(3,[some 0])]⟩
def spread : Circuit := ⟨[some 0,some 1], [.square 0 2, .lin 1 1 [[2,2]]], [(2,[some 0])]⟩

example : Squares.judge pair spread 5 = .unequalForms := by decide
example : Squares.fallback pair spread 5 = .accept := by decide
example : Squares.fallback pair spread 4 = .unknown := by decide

def source : Circuit := ⟨[some 0,some 1], [.lin 0 1 [[2,2]],.square 1 1], [(2,[some 0])]⟩
def target : Circuit := ⟨[some 0,some 1], [.rot 0 1 2,.add 0 1 2,.add 2 2 2,.square 3 2],
                             [(4,[some 1])]⟩
example (x : Nat → Int) : run (concrete x) source = run (concrete x) target :=
  Squares.sound x source target 6 (by decide)
