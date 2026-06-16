(* ::Package:: *)

(* ============================================================
   jonesRaytracer.wl
   3D field-operator raytracer for a chain of flat reflectors.

   Each surface acts on the FULL 3D E-field via a rank-2 dyadic
   operator  M = rs (s s^T) + rp (pout pin^T).  The chain is just
   left-multiplication of these.  No per-surface 2D frames are ever
   formed: you convert to a 2x2 Jones matrix only at the two ends,
   in frames you choose.

   Conventions:
     - all vectors in lab coordinates; directions need not be unit
       (they are normalized internally)
     - geometric p = k x s
     - the sign of rp you supply must match this p convention
       (negate rp if your Fresnel source assumes the opposite sense)
   ============================================================ *)

(* ---------- coefficient utilities ---------- *)

(* a plain number becomes a constant function; anything else
   (a pure Function, an InterpolatingFunction from tabulated data,
   a symbol with downvalues, ...) is assumed callable as f[alpha]. *)
asFun[x_?NumericQ] := (x &);
asFun[x_]          := x;

(* Fresnel reflection, ambient index n1 -> material index n2 (complex ok).
   Returns {rs, rp} as functions of incidence angle alpha [radians].
   For gold, pass the complex n(lambda) as n2. *)
fresnelCoeffs[n2_, n1_ : 1] := {
  Function[a,
    With[{ci = Cos[a], ct = Sqrt[1 - (n1/n2 Sin[a])^2]},
      (n1 ci - n2 ct)/(n1 ci + n2 ct)]],
  Function[a,
    With[{ci = Cos[a], ct = Sqrt[1 - (n1/n2 Sin[a])^2]},
      (n2 ci - n1 ct)/(n2 ci + n1 ct)]]
};

(* ---------- geometry helpers ---------- *)

(* some unit vector perpendicular to k (used for the normal-incidence guard) *)
perp[k_] := Normalize@If[Abs[k[[1]]] < 0.9, Cross[k, {1, 0, 0}], Cross[k, {0, 1, 0}]];

(* orthonormal transverse frame {a, b} for direction k, referenced to `up`.
   Returns a 2x3 matrix (two row vectors), ready for to2x2. *)
frameFromUp[k_, up_ : {0, 0, 1}] := Module[{kk = Normalize[k], a},
  a = If[Abs[kk . Normalize[up]] > 0.99, perp[kk], Normalize@Cross[kk, up]];
  {a, Cross[kk, a]}];

(* ---------- single reflection ---------- *)
(* elem = {normal, rs, rp}; rs, rp are numbers or functions of alpha.
   Returns {3x3 operator, outgoing direction}. *)
reflectOp[kin_, elem_] := Module[
  {nrm, rsF, rpF, kdn, alpha, kout, s, pin, pout},
  {nrm, rsF, rpF} = {Normalize@elem[[1]], asFun@elem[[2]], asFun@elem[[3]]};
  kdn   = kin . nrm;
  alpha = ArcCos[Abs[kdn]];
  kout  = kin - 2 kdn nrm;
  s     = If[Norm@Cross[kin, nrm] < 10^-9, perp[kin], Normalize@Cross[kin, nrm]];
  pin   = Cross[kin,  s];
  pout  = Cross[kout, s];
  {rsF[alpha] Outer[Times, s, s] + rpF[alpha] Outer[Times, pout, pin], kout}];

(* ---------- full chain ---------- *)
(* kin0: initial direction. elements: list of {normal, rs, rp}, hit in order.
   Returns <| "M" -> cumulative 3x3 operator,
              "kin" -> incoming dir, "kout" -> outgoing dir,
              "directions" -> all directions along the path |>. *)
traceChain[kin0_, elements_] := Module[
  {k = Normalize[kin0], M = IdentityMatrix[3], ks, mi, kn},
  ks = {k};
  Do[{mi, kn} = reflectOp[k, e]; M = mi . M; k = kn; AppendTo[ks, k], {e, elements}];
  <|"M" -> M, "kin" -> Normalize[kin0], "kout" -> k, "directions" -> ks|>];

(* ---------- 3x3 -> 2x2 Jones in chosen frames ---------- *)
(* inFrame, outFrame: each {a, b}, orthonormal and transverse to kin / kout.
   Result[[i,j]] = outFrame[[i]] . M . inFrame[[j]]. *)
to2x2[M_, inFrame_, outFrame_] := outFrame . M . Transpose[inFrame];


(* ===================== example ===================== *)
(* Two gold mirrors. Replace nGold with your n(lambda). *)

nGold = 0.18 + 3.43 I;                  (* placeholder near 633 nm *)
{rs, rp} = {1,1};

kin = {1, 0, 0};
elements = {
  (*{{-1, 1, 0}, rs, rp},
  {{1, -1, 0}, rs, rp}*)
  {{-1, 1, -\[Alpha]}, rs, rp},
  {{1, -1, \[Alpha]}, rs, rp}
}/.\[Alpha]->0.1;

res  = traceChain[kin, elements];
Mtot = res["M"];                        (* full 3x3 field operator *)

inFrame  = frameFromUp[res["kin"]];     (* lab-referenced frames (global up = z) *)
outFrame = frameFromUp[res["kout"]];
Simplify[Mtot//MatrixForm,0<\[Alpha]<0.1]
J = to2x2[Mtot, inFrame, outFrame]//Chop//MatrixForm



