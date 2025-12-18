from __future__ import annotations
from pathlib import Path
import argparse, csv, math, re, yaml
import numpy as np
from typing import Dict, Tuple, List, Optional

# ============================================================================
# CORE TRT CALCULATOR FUNCTIONS 
# ============================================================================

# Base atoms used for Horn's least-square fitting by x3dna
BASE_ATOMS_FOR_FIT = {
    "A": ["N9","C8","N7","C5","C6","N1","C2","N3","C4"],
    "G": ["N9","C8","N7","C5","C6","N1","C2","N3","C4"],
    "C": ["C5","C6","N1","C2","N3","C4"],
    "T": ["C5","C6","N1","C2","N3","C4"],
    "U": ["C5","C6","N1","C2","N3","C4"],
}

# chemical nucleotide classification
PURINES = {"A","G","DA","DG","ADE","GUA","AG"}
PYRIMS  = {"C","T","U","DC","DT","DU","CYT","THY","URI","DM","DC"}
BASE_PREFIXES = ["DA","DG","DT","DC","DM","AG","A","G","T","C","U"]
ALIASES = {
    "DTM": "DT",
    "PSU": "U",
    "OMG": "G",
    "DM": "DT",
}

# rings atoms for Pu/Py classifications
RING_ATOMS = {
    "purine":     ["N9","C8","N7","C5","C6","N1","C2","N3","C4"],
    "pyrimidine": ["C5","C6","N1","C2","N3","C4"],
}

# parser that returns the canonical residue we're looking at
def canon_resname(r: str) -> str:
    r = r.upper().strip(" []'")
    r = re.sub(r"[0-9]", "", r)
    for p in BASE_PREFIXES:
        if r.startswith(p):
            return p
    return ALIASES.get(r, r)

# returns the standard cannonical residue name (no deoxy prefix), 
# to look up x3dna atomic reference coordinates
def std_base_key(resname: str) -> str | None:
    r = canon_resname(resname)
    if r in ("A", "DA", "ADE", "AG"):
        return "A"
    if r in ("G", "DG", "GUA", "OMG"):
        return "G"
    if r in ("C", "DC", "CYT"):
        return "C"
    if r in ("T", "DT", "THY", "DTM", "DM"):
        return "T"
    if r in ("U", "DU", "URI", "PSU"):
        return "U"
    return None

# checks to see if the residue is a purine classification or not
def is_purine(resname: str) -> bool:
    return canon_resname(resname) in PURINES

# checks to see if the residue is a pyrimidine classification or not
def is_pyrimidine(resname: str) -> bool:
    return canon_resname(resname) in PYRIMS

# normalized sum function
def norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n else v

# 
def clamp(x, a=-1.0, b=1.0):
    return float(max(a, min(b, x)))

# used for previous x3dna y_bp creation: across vcetor from crystolistic sugars (NOT USED)
def get_c1_prime(atom_dict: Dict[str, np.ndarray]) -> np.ndarray | None:
    for name in ("C1'", "C1*", "C1"):
        if name in atom_dict:
            return atom_dict[name]
    return None

# Load standard base templates from x3DNA Atomic_*.pdb files, builds residue dictionary
# which holds residue base and based on Purine/Pyrimidine classifications its ring atoms
# and its atomic coordinates in an array
def load_standard_base_templates(atomic_dir: Path) -> Dict[str, Dict[str, np.ndarray]]:
    templates: Dict[str, Dict[str, np.ndarray]] = {}
    
    def parse_atomic_file(base_letter: str) -> Dict[str, np.ndarray]:
        fname = atomic_dir / f"Atomic_{base_letter}.pdb"
        if not fname.is_file():
            raise FileNotFoundError(f"Missing {fname}")
        atoms: Dict[str, np.ndarray] = {}
        with fname.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line[:6] not in ("ATOM  ", "HETATM"):  # HETATM only seen in RNA
                    continue
                name = line[12:16].strip()
                if name.startswith("H"):
                    continue
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError:
                    continue
                atoms[name] = np.array([x, y, z], float)
        return atoms
    
    for base in BASE_ATOMS_FOR_FIT.keys():
        atoms = parse_atomic_file(base)
        needed = BASE_ATOMS_FOR_FIT[base]
        filtered = {name: atoms[name] for name in needed if name in atoms}
        templates[base] = filtered
    
    return templates

# Horn's quaternion-based LS-fit, which returns reference matrix, transition O, and RMSD
def horn_ls_fit(S, E):
    S = np.asarray(S, float)
    E = np.asarray(E, float)
    n = S.shape[0]
    
    s_mean = S.mean(axis=0)
    e_mean = E.mean(axis=0)
    
    S0 = S - s_mean
    E0 = E - e_mean

    # covariance matrix
    
    C = (S0.T @ E0) / (n - 1)
    
    c11, c12, c13 = C[0]
    c21, c22, c23 = C[1]
    c31, c32, c33 = C[2]
    
    # symmetric matrix

    M = np.array([
        [c11 + c22 + c33,   c23 - c32,         c31 - c13,         c12 - c21],
        [c23 - c32,         c11 - c22 - c33,   c12 + c21,         c31 + c13],
        [c31 - c13,         c12 + c21,        -c11 + c22 - c33,   c23 + c32],
        [c12 - c21,         c31 + c13,         c23 + c32,        -c11 - c22 + c33],
    ])
    
    vals, vecs = np.linalg.eigh(M)
    q = vecs[:, np.argmax(vals)]
    q /= np.linalg.norm(q)
    
    # quaternion

    q0, q1, q2, q3 = q
    
    # reference matrix, most important thing is R (our final reference frame), 
    # and O, origin of reference frame

    R = np.array([
        [ q0*q0 + q1*q1 - q2*q2 - q3*q3, 2*(q1*q2 - q0*q3),         2*(q1*q3 + q0*q2) ],
        [ 2*(q2*q1 + q0*q3),            q0*q0 - q1*q1 + q2*q2 - q3*q3, 2*(q2*q3 - q0*q1) ],
        [ 2*(q3*q1 - q0*q2),            2*(q3*q2 + q0*q1),         q0*q0 - q1*q1 - q2*q2 + q3*q3 ],
    ])
    
    if np.linalg.det(R) < 0.0:
        R[2, :] *= -1.0
    
    o = e_mean - (R @ s_mean)
    
    F = (R @ S.T).T + o
    rmsd = math.sqrt(((F - E) ** 2).sum() / n)
    return R, o, rmsd

# this method executes the horn LS fitting procedure, returning Tuple w origin and xyz axis of reference frame
def fit_base_frame_from_template(atom_dict: Dict[str, np.ndarray],
                                 resname: str,
                                 templates: Dict[str, Dict[str, np.ndarray]]
                                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    key = std_base_key(resname)
    if key is None:
        return None
    
    templ = templates.get(key)
    if templ is None:
        return None
    
    S_list: List[np.ndarray] = []
    E_list: List[np.ndarray] = []
    
    for name, s_xyz in templ.items():
        e_xyz = atom_dict.get(name)
        if e_xyz is None:
            continue
        S_list.append(s_xyz)
        E_list.append(e_xyz)
    
    if len(E_list) < 3:
        return None
    
    S = np.stack(S_list, axis=0)
    E = np.stack(E_list, axis=0)
    
    R, o, rmsd = horn_ls_fit(S, E)
    
    x_axis = norm(R[:, 0])
    y_axis = norm(R[:, 1])
    z_axis = norm(R[:, 2])
    
    return o, x_axis, y_axis, z_axis

# gives us z_bp and origin of base-pair frame
def best_plane_normal(pts: np.ndarray):
    pts = np.asarray(pts, float)
    center = pts.mean(axis=0)
    Q = pts - center
    C = (Q.T @ Q) / (Q.shape[0] - 1)
    vals, vecs = np.linalg.eigh(C)
    n = vecs[:, 0]
    return center, norm(n)

#
def base_points_for_ring(atom_dict: Dict[str, np.ndarray], resname: str):

    if is_purine(resname):
        names = RING_ATOMS["purine"]
    elif is_pyrimidine(resname):
        names = RING_ATOMS["pyrimidine"]
    else:
        return None
    
    pts = []
    for name in names:
        v = atom_dict.get(name)
        if v is not None:
            pts.append(v)
    
    if len(pts) < 3:
        return None
    
    return np.array(pts, float)

# !!! recoded this method to build x-axis not y-axis, building the x-axis instead
#     gave me results with less vairability
# ----------------------------------------------
# builds the x_bp by the rC8 - yC6 conventions for a base pair frame. more accurate
# than C1` sugar method
# vector is built from two base pairs (pyrimidine and purine) by watson crick convention
# C8 - C6 ring atom coordinates
# direction: yC6 -> rC8 (y for pyrimidine, r for purine), also watson crick pair convention
def build_y_axis_rc8_yc6(ra: str,
                         a_atoms: Dict[str, np.ndarray],
                         rb: str,
                         b_atoms: Dict[str, np.ndarray],
                         Oa: np.ndarray,
                         Ob: np.ndarray,
                         z_bp: np.ndarray) -> np.ndarray | None:

    # Get appropriate ring atoms: C8 for purines, C6 for pyrimidines
    a_is_pur = is_purine(ra)
    b_is_pur = is_purine(rb)
    
    atom_a = a_atoms.get("C8") if a_is_pur else a_atoms.get("C6")
    atom_b = b_atoms.get("C8") if b_is_pur else b_atoms.get("C6")
    
    # Build y-axis vector
    if atom_a is not None and atom_b is not None:
        # Use ring atoms (RC8/YC6 method - x3DNA standard)
        # Direction: YC6 → RC8 (REVERSED - this fixes sign issues)
        if a_is_pur and not b_is_pur:
            # a=Purine (has C8), b=Pyrimidine (has C6)
            y0 = atom_b - atom_a  # YC6 - RC8 (REVERSED)
        elif not a_is_pur and b_is_pur:
            # a=Pyrimidine (has C6), b=Purine (has C8)
            y0 = atom_a - atom_b  # YC6 - RC8 (REVERSED)
        else:
            # Both same type (fallback: use positions)
            y0 = atom_b - atom_a
    else:
        # Fallback to C1' atoms if ring atoms missing
        c1a = get_c1_prime(a_atoms)
        c1b = get_c1_prime(b_atoms)
        
        if c1a is not None and c1b is not None:
            if a_is_pur and not b_is_pur:
                y0 = c1a - c1b
            elif not a_is_pur and b_is_pur:
                y0 = c1b - c1a
            else:
                y0 = c1b - c1a
        else:
            # Last resort: use origins
            y0 = Ob - Oa
    
    # Orthogonalize to z_bp
    y0_orth = y0 - (y0 @ z_bp) * z_bp
    
    # Normalize
    n = np.linalg.norm(y0_orth)
    if n < 1e-6:
        return None
    
    return y0_orth / n

# finally constructs the y_bp using right hand rule with z_bp and x_bp 
# of our reference frame
def pair_frame(a_atoms: Dict[str, np.ndarray],
               b_atoms: Dict[str, np.ndarray],
               templates: Dict[str, Dict[str, np.ndarray]]
               ) -> Dict[str, np.ndarray] | None:

    ra = a_atoms.get("_resname", "")
    rb = b_atoms.get("_resname", "")
    
    # Try LS fit
    fa = fit_base_frame_from_template(a_atoms, ra, templates)
    fb = fit_base_frame_from_template(b_atoms, rb, templates)
    
    if fa is not None and fb is not None:
        Oa, xa, ya, za = fa
        Ob, xb, yb, zb = fb
    else:
        # Fallback to ring plane
        pa = base_points_for_ring(a_atoms, ra)
        pb = base_points_for_ring(b_atoms, rb)
        if pa is None or pb is None:
            return None
        Oa, za = best_plane_normal(pa)
        Ob, zb = best_plane_normal(pb)
    
    # Align z axes
    if za @ zb < 0.0:
        zb = -zb
        yb = -yb  # Also flip y for consistency
    
    # z-axis
    z_bp = norm(za + zb)
    if np.linalg.norm(z_bp) < 1e-6:
        z_bp = norm(za)
    
    # y-axis from RC8→YC6 (x3DNA method - LONG AXIS)
    y_bp = build_y_axis_rc8_yc6(ra, a_atoms, rb, b_atoms, Oa, Ob, z_bp)
    if y_bp is None:
        return None
    
    # x-axis from cross product (SHORT AXIS)
    x_bp = norm(np.cross(y_bp, z_bp))
    
    # Right-handed check
    if np.linalg.det(np.c_[x_bp, y_bp, z_bp]) < 0.0:
        y_bp = -y_bp
        x_bp = norm(np.cross(y_bp, z_bp))
    
    O_bp = 0.5 * (Oa + Ob)
    
    return {"O": O_bp, "x": x_bp, "y": y_bp, "z": z_bp}

# rodrigues rotation formula of rotation for a middle/ step frame
def rotate_about_axis(v, axis, angle):
    a = norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(a, v) * s + a * (a @ v) * (1 - c)

# constructs step parameters using middle frame construction methods.
# returns a list of the inter-pair geometry: shift, slide, rise, tilt, roll, twist
# both translational and rotational
def trt_from_pair_frames(frames):
    rows = []
    for i in range(len(frames) - 1):
        p1, p2 = frames[i], frames[i + 1]
        x1, y1, z1, O1 = p1["x"], p1["y"], p1["z"], p1["O"]
        x2, y2, z2, O2 = p2["x"], p2["y"], p2["z"], p2["O"]
        
        # Middle frame z-axis (average of base-pair z-axes)
        z_m = norm(z1 + z2)
        
        # Project y-axes onto middle plane, then average
        y1_proj = y1 - (y1 @ z_m) * z_m
        y2_proj = y2 - (y2 @ z_m) * z_m
        y_m = norm(y1_proj + y2_proj)
        
        # x-axis from cross product (right-handed)
        x_m = norm(np.cross(y_m, z_m))
        
        # Bending angle and hinge axis
        G = math.acos(clamp(z1 @ z2, -1.0, 1.0))
        h0 = np.cross(z1, z2)
        
        # Project hinge onto middle plane
        h = h0 - (h0 @ z_m) * z_m
        h = norm(h) if np.linalg.norm(h) > 1e-12 else np.array([1.0, 0.0, 0.0])
        
        # Phase angle (measured from roll axis toward tilt axis)
        phi = math.atan2(h @ x_m, h @ y_m)
        
        # Tilt and Roll (NO negatives - like working script)
        roll = math.degrees(G * math.cos(phi))
        tilt = math.degrees(G * math.sin(phi))
        
        # Twist (still uses rotated y-axes per x3DNA)
        y1r = rotate_about_axis(y1, h, +G / 2.0)
        y2r = rotate_about_axis(y2, h, -G / 2.0)
        cos_twist = clamp(y1r @ y2r, -1.0, 1.0)
        sin_twist = z_m @ np.cross(y1r, y2r)
        twist = math.degrees(math.atan2(sin_twist, cos_twist))
        
        # Translations (NO negatives - like working script)
        d = O2 - O1
        shift = float(d @ x_m)
        slide = float(d @ y_m)
        rise = float(d @ z_m)
        
        # Direct output - no swaps
        rows.append((i + 1, shift, slide, rise, tilt, roll, twist))
    
    return rows

# by watson crick pair convention this enforces that reference frames point the same
# direction before base-pair frame construction
def enforce_frame_continuity(frames: List[Dict[str, np.ndarray]]):
    fixed: List[Dict[str, np.ndarray]] = []
    for i, f in enumerate(frames):
        g = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in f.items()}
        if i > 0:
            prev = fixed[-1]
            if (prev["z"] @ g["z"]) < 0.0:
                g["x"] *= -1.0
                g["y"] *= -1.0
                g["z"] *= -1.0
            elif (prev["y"] @ g["y"]) < 0.0:
                g["x"] *= -1.0
                g["y"] *= -1.0
        fixed.append(g)
    return fixed

# ============================================================================
# STREAMING TRAJECTORY PROCESSING
# ============================================================================


# Yield one dict per MODEL:
      # { (chainID, resSeq) : { atomName: np.array([x,y,z]), "_resname": resn } }
      # chainID with these PDBs were blank
      # resSeq: residue sequence number, also used for residue pairing
      # atomName: ring atom based on chemical classifications and its xyz coordinates
      # _resname: residue base name i.e DA...
def iter_models_as_residues(pdb_path: Path):

    residues: Dict[Tuple[str,int], Dict[str,np.ndarray]] = {}
    occ_best: Dict[Tuple[str,int,str], float] = {}
    
    saw_model = False
    in_model = False
    
    def flush_current():
        nonlocal residues, occ_best
        if residues:
            out = residues
            residues = {}
            occ_best = {}
            return out
        return None
    
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                saw_model = True
                in_model = True
                residues = {}
                occ_best = {}
                continue
            if line.startswith("ENDMDL"):
                in_model = False
                m = flush_current()
                if m is not None:
                    yield m
                continue
            
            if not saw_model:
                in_model = True
            
            if in_model and (line.startswith("ATOM") or line.startswith("HETATM")) and len(line) >= 54:
                atom = line[12:16].strip()
                alt  = line[16].strip()
                resn = line[17:20].strip()
                chain = (line[21] if len(line) > 21 else " ").strip() or " "
                try:
                    resi = int(line[22:26])
                    x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                except ValueError:
                    continue
                try:
                    occ = float(line[54:60])
                except ValueError:
                    occ = 1.0
                
                if alt not in ("", "A"):
                    continue
                
                tag = (chain, resi, atom)
                if occ >= occ_best.get(tag, -1.0):
                    occ_best[tag] = occ
                    slot = residues.setdefault((chain, resi), {})
                    slot[atom] = np.array([x, y, z], float)
                    if "_resname" not in slot:
                        slot["_resname"] = resn
        
        if in_model:
            m = flush_current()
            if m is not None:
                yield m

# loads a pairmap YAML object and gives a list of A chain ID's, A residue sequance number,
# B chain ID, B residue sequence number
def load_pairmap(pairmap_path: Path) -> List[Tuple[str, int, str, int]]:
    with pairmap_path.open("r", encoding="utf-8") as f:
        pairs = yaml.safe_load(f)
    
    canonical_keys = []
    for p in pairs:
        a_chain = p["a"]["chain"]
        a_resi = int(p["a"]["resSeq"])
        b_chain = p["b"]["chain"]
        b_resi = int(p["b"]["resSeq"])
        canonical_keys.append((a_chain, a_resi, b_chain, b_resi))
    
    return canonical_keys

# returns ring atoms for a specific chainID and residue sequence number
def lookup_residue(residues, chain, resi):
    cand = residues.get((chain, resi))
    if cand:
        return cand
    for alt in [" ", "A"]:
        c = residues.get((alt, resi))
        if c:
            return c
    return None

# builds base-pair frames for all standard canonical pairs in this MODEL/ frame. 
def build_frames_from_residues(residues: Dict[Tuple[str,int], Dict[str,np.ndarray]],
                               canonical_keys: List[Tuple[str, int, str, int]],
                               templates: Dict[str, Dict[str, np.ndarray]]
                               ) -> List[Optional[Dict[str, np.ndarray]]]:
    frames: List[Optional[Dict[str, np.ndarray]]] = []
    
    for a_chain, a_resi, b_chain, b_resi in canonical_keys:
        a = lookup_residue(residues, a_chain, a_resi)
        b = lookup_residue(residues, b_chain, b_resi)
        
        if not a or not b:
            frames.append(None)
            continue
        
        fr = pair_frame(a, b, templates)
        frames.append(fr)
    
    # Enforce continuity
    if frames:
        frames = enforce_frame_continuity(frames)
    
    return frames

# ============================================================================
# MAIN
# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, help="trajectory PDB with MODEL records")
    ap.add_argument("--pairs", required=True, help="pairmap YAML")
    ap.add_argument("--x3dna-config", default="x3dna_config", help="directory with Atomic_*.pdb templates")
    ap.add_argument("--out", default="tables/trt_stream.csv")
    ap.add_argument("--every", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0=all)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    
    traj_path = Path(args.traj)
    pairmap_path = Path(args.pairs)
    out_path = Path(args.out)
    x3dna_config = Path(args.x3dna_config)
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load templates once
    if args.debug:
        print(f"[debug] Loading x3DNA templates from {x3dna_config}")
    templates = load_standard_base_templates(x3dna_config)
    
    # Load canonical pairmap
    canonical_keys = load_pairmap(pairmap_path)
    if args.debug:
        print(f"[debug] Loaded {len(canonical_keys)} canonical pairs from {pairmap_path}")
    
    # Previous frame for filling missing pairs
    prev_frames: List[Optional[Dict[str, np.ndarray]]] = [None] * len(canonical_keys)
    
    wrote_header = False
    frames_done = 0
    
    with out_path.open("w", newline="") as fout:
        w = csv.writer(fout)
        
        for idx, residues in enumerate(iter_models_as_residues(traj_path), start=1):
            if idx % args.every != 0:
                continue
            
            try:
                # Build base-pair frames using x3DNA RC8-YC6 method
                frames_this = build_frames_from_residues(residues, canonical_keys, templates)
                
                if args.debug and idx % 10 == 0:
                    raw_pairs = sum(1 for f in frames_this if f is not None)
                    print(f"[debug] frame {idx}: built {raw_pairs}/{len(frames_this)} pairs")
            
            except Exception as e:
                if args.debug:
                    print(f"[debug] frame {idx}: skipped due to error: {e}")
                continue
            
            if not frames_this:
                continue
            
            # Fill missing pairs from previous frame
            filled_frames = []
            incomplete = False
            for j, cur in enumerate(frames_this):
                if cur is None:
                    if prev_frames[j] is None:
                        incomplete = True
                        if args.debug:
                            key = canonical_keys[j]
                            print(f"[debug] frame {idx}: missing pair {j+1} {key}, no previous frame; skipping")
                        break
                    else:
                        filled_frames.append(prev_frames[j])
                else:
                    filled_frames.append(cur)
                    prev_frames[j] = cur
            
            if incomplete or not filled_frames:
                continue
            
            # Compute TRT parameters
            rows = trt_from_pair_frames(filled_frames)
            if not rows:
                continue
            
            if not wrote_header:
                w.writerow(["frame", "step", "shift", "slide", "rise", "tilt", "roll", "twist"])
                wrote_header = True
            
            for step, sh, sl, ri, ti, ro, tw in rows:
                w.writerow([idx, step, sh, sl, ri, ti, ro, tw])
            
            frames_done += 1
            if args.max_frames and frames_done >= args.max_frames:
                break
            
            if args.debug and frames_done % 50 == 0:
                print(f"[debug] processed {frames_done} frames")
    
    print(f"Done. Wrote {out_path}. Frames processed: {frames_done}")
    print(f"Using x3DNA RC8-YC6 method for y-axis construction")

if __name__ == "__main__":
    main()

