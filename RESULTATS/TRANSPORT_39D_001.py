import json
import shutil
from pathlib import Path
import sympy as sp

BASE = Path.cwd()
OUT = BASE / "TRANSPORT_39D_001.txt"
assert not OUT.exists(), f"Rapport deja existant : {OUT}"

REP = json.loads((BASE / "REPRESENTATIONS_EXACTES.json").read_text())
DEC = json.loads((BASE / "DECOMPOSITION_EXACTE.json").read_text())

noms = ["xyz", "xzy", "yxz", "yzx", "zxy", "zyx"]

B = sp.Matrix(DEC["base_standard"])
pivots = list(B.T.rref()[1])
Bp = B[pivots, :]

C = {}
C39 = {}

for k in noms:
    A39 = sp.Matrix(REP["matrices"][k])
    assert A39.shape == (39, 39)
    C39[k] = A39

    C[k] = Bp.inv() * (A39 * B)[pivots, :]
    assert A39 * B == B * C[k]

I26 = sp.eye(26)
s = C["xzy"]
r = C["yzx"]
ri = C["zxy"]

U = sp.Matrix.hstack(*(s-I26).nullspace())
assert U.shape == (26, 13)

W = (r-ri)*U

Q = sp.Matrix.hstack(*[
    v
    for j in range(13)
    for v in (U[:, j], W[:, j])
])

assert Q.shape == (26, 26)
assert Q.rank() == 26

X = B*Q
assert X.shape == (39, 26)
assert X.rank() == 26

G = X.T*X
assert G.det() != 0

Qi = Q.inv()
D = {k: sp.simplify(Qi*C[k]*Q) for k in noms}

# Metrique invariante
Ginv = sp.zeros(26)

for k in noms:
    Ginv += D[k].T*G*D[k]

Ginv = sp.simplify(Ginv/6)

assert Ginv == Ginv.T
assert Ginv.det() != 0

# Extraction de H et J
J = Ginv[0:2, 0:2]
assert J.det() != 0

H = sp.zeros(13)

for i in range(13):
    for j in range(13):
        bloc = Ginv[2*i:2*i+2, 2*j:2*j+2]
        H[i, j] = sp.simplify(
            sp.trace(J.inv()*bloc)/2
        )
        assert sp.simplify(
            bloc-H[i, j]*J
        ) == sp.zeros(2)

assert H == H.T
assert H.det() != 0
assert all(
    H[:i, :i].det().is_positive is True
    for i in range(1, 14)
)

L = H.cholesky()
assert sp.simplify(H-L*L.T) == sp.zeros(13)

LT = L.T
LTi = LT.inv()

def relever(K):
    A = sp.zeros(26)
    for i in range(13):
        for j in range(13):
            A[2*i:2*i+2, 2*j:2*j+2] = (
                K[i, j]*sp.eye(2)
            )
    return A

# Construction des 78 generateurs
generateurs = []

for i in range(13):
    for j in range(i+1, 13):
        S = sp.zeros(13)
        S[i, j] = 1
        S[j, i] = -1

        K = sp.simplify(LTi*S*LT)
        A = relever(K)

        assert sp.simplify(
            A.T*Ginv+Ginv*A
        ) == sp.zeros(26)

        for nom in noms:
            assert sp.simplify(
                A*D[nom]-D[nom]*A
            ) == sp.zeros(26)

        generateurs.append(A)

assert len(generateurs) == 78

# Transport dans les coordonnees originales de dimension 39.
# Cette extension agit par zero sur le complement
# orthogonal euclidien du sous-espace image de X.

Gi = G.inv()
Xleft = Gi*X.T

P = X*Xleft

assert sp.simplify(P*P-P) == sp.zeros(39)
assert sp.simplify(P*X-X) == sp.zeros(39, 26)

# Metrique semi-definie transportee en dimension 39.
G39 = X*Gi*Ginv*Gi*X.T

assert sp.simplify(G39-G39.T) == sp.zeros(39)
assert G39.rank() == 26

generateurs39 = []

for A in generateurs:
    A39 = sp.simplify(X*A*Xleft)

    # La restriction doit redonner exactement A.
    assert sp.simplify(Xleft*A39*X-A) == sp.zeros(26)

    # L'image reste dans le sous-espace de dimension 26.
    assert sp.simplify(P*A39-A39) == sp.zeros(39)

    # L'action est nulle sur le complement orthogonal.
    assert sp.simplify(A39*(sp.eye(39)-P)) == sp.zeros(39)

    # Condition metrique pour la metrique transportee.
    assert sp.simplify(
        A39.T*G39+G39*A39
    ) == sp.zeros(39)

    generateurs39.append(A39)

# Independance des 78 matrices en dimension 39.
colonnes = [
    A.reshape(1521, 1)
    for A in generateurs39
]

rang39 = sp.Matrix.hstack(*colonnes).rank()
assert rang39 == 78

# Controle des crochets en dimension 39.
nb_crochets = 0

for i in range(78):
    for j in range(78):
        gauche = (
            generateurs39[i]*generateurs39[j]
            - generateurs39[j]*generateurs39[i]
        )

        droite = X*(
            Xleft*gauche*X
        )*Xleft

        assert sp.simplify(gauche-droite) == sp.zeros(39)
        nb_crochets += 1

assert nb_crochets == 6084

# Test independant : commutation avec les six actions
# originales de dimension 39.
commutations = {}

for nom in noms:
    T = C39[nom]
    ok = True

    for A39 in generateurs39:
        if sp.simplify(T*A39-A39*T) != sp.zeros(39):
            ok = False
            break

    commutations[nom] = ok

# Rapport
lines = [
    "=== TRANSPORT DES ROTATIONS EN DIMENSION 39 ===",
    "",
    "Dimension ambiante : 39",
    "Dimension du sous-espace : 26",
    "Nombre de generateurs : 78",
    f"Rang de X : {X.rank()}",
    f"Rang du projecteur P : {P.rank()}",
    "",
    "=== TRANSPORT ===",
    "Formule : A39 = X*A*(X.T*X)^(-1)*X.T",
    f"Nombre de matrices 39x39 : {len(generateurs39)}",
    f"Rang des 78 matrices transportees : {rang39}",
    "Restriction exacte au sous-espace : True",
    "Image contenue dans le sous-espace : True",
    "Action nulle sur le complement orthogonal : True",
    "",
    "=== METRIQUE TRANSPORTEE ===",
    f"Rang de la metrique G39 : {G39.rank()}",
    "Symetrie exacte : True",
    "Condition infinitesimale metrique : True",
    "",
    "=== CROCHETS ===",
    f"Crochets controles : {nb_crochets}",
    "Relations exactes conservees : True",
    "",
    "=== COMMUTATION AVEC LES ACTIONS 39D ===",
]

for nom in noms:
    lines.append(f"{nom} : {commutations[nom]}")

lines += [
    "",
    "=== FIN ===",
]

rapport = "\n".join(lines) + "\n"
OUT.write_text(rapport)

print(rapport)
print(f"RAPPORT : {OUT}")

DOWNLOADS = (
    Path.home() / "storage" / "downloads"
)
DOWNLOADS.mkdir(parents=True, exist_ok=True)

DEST = DOWNLOADS / OUT.name
assert not DEST.exists(), f"Copie deja existante : {DEST}"

shutil.copy2(OUT, DEST)
print(f"COPIE ANDROID : {DEST}")
