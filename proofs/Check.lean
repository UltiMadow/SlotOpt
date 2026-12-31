import Squares
open SlotOpt
open SlotOpt.Ideal

structure Job where
  key : String
  src : Circuit
  dst : Circuit
  limit : Nat
  deriving Lean.FromJson

def main (args : List String) : IO Unit := do
  let path :: flags := args | throw (IO.userError "expected a JSON-lines file")
  let method ← match flags with
    | [] | ["full"] => pure judge
    | ["local"] => pure Squares.judge
    | ["fallback"] => pure Squares.fallback
    | _ => throw (IO.userError "expected full, local or fallback")
  let h ← IO.FS.Handle.mk path .read
  repeat
    let line ← h.getLine
    if line.isEmpty then break
    let .ok j := Lean.Json.parse line | throw (IO.userError "invalid JSON")
    match (Lean.fromJson? j : Except String Job) with
    | .error e => throw (IO.userError e)
    | .ok job =>
      let start ← IO.monoNanosNow
      let status := match method job.src job.dst job.limit with
        | .accept => "accept"
        | .unequalForms => "unequalForms"
        | .invalid => "invalid"
        | .unknown => "unknown"
      let finish ← IO.monoNanosNow
      let extra := if flags.isEmpty then "" else "," ++ toString (finish-start)
      IO.println (job.key ++ "," ++ status ++ extra)
