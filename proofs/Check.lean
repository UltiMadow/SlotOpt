import Ideal
open SlotOpt.Ideal

structure Job where
  key : String
  src : Circuit
  dst : Circuit
  limit : Nat
  deriving Lean.FromJson

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected a JSON-lines file")
  let h ← IO.FS.Handle.mk path .read
  repeat
    let line ← h.getLine
    if line.isEmpty then break
    let .ok j := Lean.Json.parse line | throw (IO.userError "invalid JSON")
    match (Lean.fromJson? j : Except String Job) with
    | .error e => throw (IO.userError e)
    | .ok job =>
      let status := match judge job.src job.dst job.limit with
        | .accept => "accept"
        | .unequalForms => "unequalForms"
        | .invalid => "invalid"
        | .unknown => "unknown"
      IO.println (job.key ++ "," ++ status)
