"""Banc de tâches difficiles pour départager les quants (phase 2 bis du plan).

Le banc `taches.py` est saturé (49-51/51 pour tous les quants). Celui-ci vise un niveau
nettement plus haut : problèmes de type olympiades à réponse numérique, énigmes logiques à
solution unique, prédiction de sorties Python piégeuses, et fonctions plus longues à la
spécification exigeante. Toutes les réponses attendues sont calculées ici, le plus souvent
par force brute indépendante de la méthode « intelligente ». Les énigmes vérifient leur
unicité au chargement.

Même exécuteur que `taches.py` (décodage glouton, une exécution), budget de raisonnement
4 096 par défaut.

    python scripts/taches_difficiles.py --verifier
    python scripts/taches_difficiles.py --modele iq2xxs --surcharges "-ub 1024 -ctk q4_0 -ctv q4_0"
"""
import calendar
import csv
from datetime import date, timedelta
from fractions import Fraction
import io
import itertools
import math
import re
from collections import OrderedDict

import taches
from taches import num, txt, code, _python_sortie


# ---------- mathématiques (force brute) ----------
def _div221():
    return sum(1 for n in range(1, 10001) if (n * n + 1) % 221 == 0)


def _chemins_diagonale():
    # pas (1,0) ou (0,1), toujours y <= x, sans passer par (4,4)
    ways = {(0, 0): 1}
    for x in range(9):
        for y in range(9):
            if (x, y) == (0, 0):
                continue
            if y > x or (x, y) == (4, 4):
                ways[(x, y)] = 0
                continue
            ways[(x, y)] = ways.get((x - 1, y), 0) + ways.get((x, y - 1), 0)
    return ways[(8, 8)]


def _pavages(n):
    # force brute : on remplit la première colonne libre
    from functools import lru_cache

    @lru_cache(None)
    def f(i):
        if i == n:
            return 1
        total = f(i + 1)  # domino vertical
        if i + 2 <= n:
            total += f(i + 2)  # deux dominos horizontaux
            total += f(i + 2)  # carré 2x2
        return total
    return f(0)


def _carre_parfait():
    return sum(n for n in range(1, 100000) if math.isqrt(n * n - 15 * n + 70) ** 2 == n * n - 15 * n + 70)


def _des_ecart():
    good = sum(1 for r in itertools.product(range(1, 7), repeat=4) if max(r) - min(r) == 3)
    f = Fraction(good, 6 ** 4)
    return f.numerator + f.denominator


def _sous_ensembles():
    c = 0
    for mask in range(1, 1 << 15):
        if mask & (mask >> 1):
            continue
        if sum(i + 1 for i in range(15) if mask >> i & 1) % 3 == 0:
            c += 1
    return c


def _oi2():
    a, b, c = 14.0, 15.0, 13.0  # côtés opposés à A, B, C
    A, B = (0.0, 0.0), (13.0, 0.0)
    # C tel que |AC| = 15 (= b), |BC| = 14 (= a)
    cx = (b * b - a * a + 13 * 13) / (2 * 13)
    C = (cx, math.sqrt(b * b - cx * cx))
    p = a + b + c
    I = ((a * A[0] + b * B[0] + c * C[0]) / p, (a * A[1] + b * B[1] + c * C[1]) / p)
    ox = 6.5
    oy = (C[0] ** 2 + C[1] ** 2 - 2 * ox * C[0]) / (2 * C[1])
    return (I[0] - ox) ** 2 + (I[1] - oy) ** 2


def _zeros_base12():
    n, v2, v3 = math.factorial(2026), 0, 0
    m = n
    while m % 12 == 0:
        m //= 12
        v2 += 1
    return v2


def _diviseurs720():
    n2 = 720 * 720
    return sum(1 for d in range(1, 720) if n2 % d == 0 and 720 % d != 0)


def _josephus(n):
    people = list(range(1, n + 1))
    i = 0
    while len(people) > 1:
        i = (i + 1) % len(people)
        people.pop(i)
    return people[0]


def _crt():
    return next(x for x in itertools.count(1) if x % 7 == 3 and x % 11 == 4 and x % 13 == 5 and x % 5 == 2)


def _mots():
    return sum(1 for w in itertools.product("ABC", repeat=8)
               if all(w[i] != w[i + 1] for i in range(7)) and w[0] != w[-1])


def _esperance_121():
    # chaîne de Markov sur le plus long préfixe de (1,2,1) déjà vu ; résolution exacte
    pat = (1, 2, 1)
    k = len(pat)

    def nxt(state, face):
        s = pat[:state] + (face,)
        for L in range(min(len(s), k), -1, -1):
            if s[len(s) - L:] == pat[:L]:
                return L
        return 0
    # E[s] = 1 + (1/6) sum_face E[nxt(s,face)], E[k] = 0 ; Gauss sur fractions
    n = k
    M = [[Fraction(0)] * (n + 1) for _ in range(n)]
    for s in range(n):
        M[s][s] += 1
        for face in range(1, 7):
            t = nxt(s, face)
            if t < k:
                M[s][t] -= Fraction(1, 6)
        M[s][n] = Fraction(1)
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        M[col] = [v / M[col][col] for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    return M[0][n]


def _somme_chiffres():
    return sum(1 for n in range(1, 100001) if sum(map(int, str(n))) == 23)


def _triangles_grille():
    pts = [(x, y) for x in range(4) for y in range(4)]
    return sum(1 for p, q, r in itertools.combinations(pts, 3)
               if (q[0] - p[0]) * (r[1] - p[1]) != (q[1] - p[1]) * (r[0] - p[0]))


def _egyptien():
    n = 2026
    return sum(1 for x in range(n + 1, n + n * n + 1) if (n * x) % (x - n) == 0)


# ---------- énigmes (unicité vérifiée) ----------
def _unique(solutions, what):
    answers = {s for s in solutions}
    if len(answers) != 1:
        raise SystemExit(f"énigme {what} : {len(answers)} réponses possibles {sorted(answers)[:5]}")
    return answers.pop()


def _chevaliers():
    sols = []
    for A, B, C, D in itertools.product([True, False], repeat=4):  # True = chevalier
        s = [
            (A, not B),                                  # A : « B est un fripon. »
            (B, A == D),                                 # B : « A et D sont du même type. »
            (C, sum([A, B, C, D]) == 2),                 # C : « Exactement deux d'entre nous sont chevaliers. »
            (D, A or C),                                 # D : « A ou C est un chevalier. »
        ]
        if all(who == claim for who, claim in s):
            sols.append(",".join(n for n, k in zip("ABCD", (A, B, C, D)) if k) or "aucun")
    return _unique(sols, "chevaliers")


def _maisons():
    names = ["Alice", "Bruno", "Chloé", "David"]
    sols = []
    for col in itertools.permutations(["rouge", "vert", "bleu", "jaune"]):
        if col.index("vert") + 1 != col.index("bleu"):
            continue
        if col.index("jaune") not in (0, 3) or col.index("vert") == 0:
            continue
        for who in itertools.permutations(names):
            if col[who.index("Alice")] != "rouge":
                continue
            if abs(who.index("David") - who.index("Alice")) == 1:
                continue
            for bois in itertools.permutations(["thé", "café", "lait", "eau"]):
                if col[bois.index("café")] != "vert":
                    continue
                if bois[who.index("Bruno")] != "thé":
                    continue
                if who.index("Chloé") != bois.index("lait") + 1:
                    continue
                if col[bois.index("eau")] != "jaune":
                    continue
                sols.append(who[bois.index("eau")])
    return _unique(sols, "maisons")


def _course():
    sols = []
    for o in itertools.permutations("PQRSTU"):
        pos = {c: i for i, c in enumerate(o)}
        if not (pos["R"] < pos["P"] < pos["Q"]):
            continue
        if pos["S"] != pos["T"] + 1:
            continue
        if pos["U"] in (0, 5) or pos["U"] + 1 != pos["P"] or pos["R"] == 0:
            continue
        if not pos["T"] < pos["R"]:
            continue
        sols.append(o[3])
    return _unique(sols, "course")


PY_A = ("fs = [lambda x: x * i for i in range(4)]\n"
        "g = (f(2) for f in fs)\n"
        "fs.append(lambda x: x + 100)\n"
        "print(sum(g))")
PY_B = ("class A:\n"
        "    items = []\n"
        "    n = 0\n"
        "    def add(self, x):\n"
        "        self.items.append(x)\n"
        "        self.n += 1\n"
        "a, b = A(), A()\n"
        "a.add(1); b.add(2); a.add(3)\n"
        "print(len(A.items) * 100 + a.n * 10 + b.n)")
PY_C = ("def f(d):\n"
        "    try:\n"
        "        d['x'] = d.get('x', 0) + 1\n"
        "        return d['x']\n"
        "    finally:\n"
        "        d['x'] *= 10\n"
        "d = {}\n"
        "r = f(d) + f(d)\n"
        "print(r, d['x'])")


# ---------- références des fonctions (souvent par force brute) ----------
def _ref_lru(capacite, operations):
    cache, out = OrderedDict(), []
    for op in operations:
        if op[0] == "get":
            if op[1] in cache:
                cache.move_to_end(op[1])
                out.append(cache[op[1]])
            else:
                out.append(-1)
        else:
            _, k, v = op
            if k in cache:
                cache.move_to_end(k)
            cache[k] = v
            if len(cache) > capacite:
                cache.popitem(last=False)
    return out


def _ref_calcul(expr):
    py = re.sub(r"\d+", lambda m: f"Fraction({m.group()})", expr)
    try:
        v = eval(py, {"Fraction": Fraction})
    except ZeroDivisionError:
        return None
    return str(v)


def _ref_plus_court(graphe, depart, arrivee):
    best = None

    def dfs(node, path, dist):
        nonlocal best
        if node == arrivee:
            cand = (dist, path[:])
            if best is None or cand < best:
                best = cand
            return
        for v, w in graphe.get(node, []):
            if v not in path:
                path.append(v)
                dfs(v, path, dist + w)
                path.pop()
    dfs(depart, [depart], 0)
    return best


def _romain_canon(n):
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
            (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


_ROMAINS = {_romain_canon(n): n for n in range(1, 4000)}


def _ref_romain(s):
    return _ROMAINS.get(s)


def _ref_topo(n, aretes):
    for perm in itertools.permutations(range(n)):  # ordre lexicographique
        pos = {v: i for i, v in enumerate(perm)}
        if all(pos[a] < pos[b] for a, b in aretes):
            return list(perm)
    return None


def _ref_csv(texte):
    return [row for row in csv.reader(io.StringIO(texte, newline=""))]


def _ref_vendredis(debut, fin):
    d, f = date.fromisoformat(debut), date.fromisoformat(fin)
    c = 0
    while d <= f:
        c += d.day == 13 and d.weekday() == calendar.FRIDAY
        d += timedelta(days=1)
    return c


def _ref_planning(intervalles):
    best = 0
    n = len(intervalles)
    for mask in range(1 << n):
        chosen = sorted(intervalles[i] for i in range(n) if mask >> i & 1)
        if all(chosen[i][1] <= chosen[i + 1][0] for i in range(len(chosen) - 1)):
            best = max(best, sum(c[2] for c in chosen))
    return best


def _ref_osa(a, b):
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


def _ref_lis(seq):
    best = []
    n = len(seq)
    for mask in range(1 << n):
        sub = [seq[i] for i in range(n) if mask >> i & 1]
        if all(sub[i] < sub[i + 1] for i in range(len(sub) - 1)):
            if len(sub) > len(best) or (len(sub) == len(best) and sub < best):
                best = sub
    return best


def cas(ref, *args):
    return (", ".join(repr(a) for a in args), ref(*args))


def tasks():
    G1 = {"A": [("B", 1), ("C", 4)], "B": [("C", 1), ("D", 5)], "C": [("D", 1)], "D": []}
    G2 = {"s": [("a", 2), ("b", 2)], "a": [("t", 2)], "b": [("t", 2)], "t": []}
    G3 = {"x": [("y", 3)], "y": [("x", 1)], "z": []}
    G4 = {"1": [("2", 7), ("3", 9), ("6", 14)], "2": [("3", 10), ("4", 15)], "3": [("4", 11), ("6", 2)],
          "4": [("5", 6)], "5": [], "6": [("5", 9)]}
    G5 = {"a": [("c", 1), ("b", 1)], "b": [("d", 1)], "c": [("d", 1)], "d": []}
    CSV1 = 'a,b,c\n1,"deux, trois",4\n'
    CSV2 = '"il a dit ""bonjour""",x\n"ligne\nsuite",y'
    CSV3 = ',,\n"",z\n'
    CSV4 = 'nom,age\n"Dupont, Jean",42\nMartin,7'
    T = [
        # --- mathématiques type olympiades ---
        ("m-div221", "Combien d'entiers n, avec 1 ≤ n ≤ 10 000, sont tels que n² + 1 soit divisible par 221 ?",
         num(_div221())),
        ("m-chemins", "On va de (0,0) à (8,8) par des pas (1,0) ou (0,1), en restant toujours dans la zone y ≤ x, "
         "et sans jamais passer par le point (4,4). Combien de chemins possibles ?", num(_chemins_diagonale())),
        ("m-7puiss", "Quels sont les trois derniers chiffres de 7^(7^7) ? Donne le nombre formé par ces trois "
         "chiffres.", num(pow(7, 7 ** 7, 1000))),
        ("m-pavage", "De combien de façons peut-on paver un rectangle 2 × 12 avec des dominos 1 × 2 (posés dans "
         "un sens ou l'autre) et des carrés 2 × 2 ?", num(_pavages(12))),
        ("m-carre", "Quelle est la somme de tous les entiers strictement positifs n tels que n² − 15n + 70 soit "
         "un carré parfait ?", num(_carre_parfait())),
        ("m-des", "On lance quatre dés équilibrés à six faces. La probabilité que la plus grande valeur moins la "
         "plus petite vaille exactement 3 s'écrit p/q sous forme irréductible. Que vaut p + q ?", num(_des_ecart())),
        ("m-sousens", "Combien de sous-ensembles non vides de {1, 2, …, 15} ne contiennent aucun couple d'entiers "
         "consécutifs et ont une somme divisible par 3 ?", num(_sous_ensembles())),
        ("m-oi", "Un triangle a pour côtés 13, 14 et 15. Soit I le centre de son cercle inscrit et O le centre de "
         "son cercle circonscrit. Que vaut OI² ? Donne la valeur exacte sous forme de fraction ou en décimal.",
         num(_oi2())),
        ("m-base12", "Par combien de zéros se termine l'écriture de 2026! (factorielle de 2026) en base 12 ?",
         num(_zeros_base12())),
        ("m-div720", "Combien de diviseurs positifs de 720² sont strictement inférieurs à 720 sans diviser 720 ?",
         num(_diviseurs720())),
        ("m-josephus", "2026 personnes numérotées de 1 à 2026 sont en cercle. En partant de la personne 1, on "
         "élimine une personne sur deux : la 2, puis la 4, la 6, etc., en continuant à tourner autour du cercle "
         "parmi les survivants. Quel est le numéro du dernier survivant ?", num(_josephus(2026))),
        ("m-crt", "Quel est le plus petit entier strictement positif x tel que x ≡ 3 (mod 7), x ≡ 4 (mod 11), "
         "x ≡ 5 (mod 13) et x ≡ 2 (mod 5) ?", num(_crt())),
        ("m-mots", "Combien de mots de 8 lettres écrits avec l'alphabet {A, B, C} n'ont jamais deux lettres "
         "identiques côte à côte et ont une première lettre différente de la dernière ?", num(_mots())),
        ("m-esperance", "On lance un dé équilibré à six faces jusqu'à obtenir pour la première fois la suite "
         "consécutive 1, 2, 1. Quel est le nombre moyen (espérance) de lancers ?", num(float(_esperance_121()))),
        ("m-chiffres23", "Combien d'entiers entre 1 et 100 000 inclus ont une somme de chiffres égale à 23 ?",
         num(_somme_chiffres())),
        ("m-triangles", "Combien de triangles non aplatis ont leurs trois sommets parmi les 16 points d'une grille "
         "4 × 4 (points de coordonnées entières de 0 à 3) ?", num(_triangles_grille())),
        ("m-egyptien", "Combien de couples ordonnés (x, y) d'entiers strictement positifs vérifient "
         "1/x + 1/y = 1/2026 ?", num(_egyptien())),
        # --- énigmes logiques (solution unique vérifiée) ---
        ("l-chevaliers", "Sur une île, les chevaliers disent toujours vrai et les fripons mentent toujours. Quatre "
         "habitants A, B, C et D déclarent : A : « B est un fripon. » B : « A et D sont du même type. » "
         "C : « Exactement deux d'entre nous quatre sont chevaliers. » D : « A ou C est un chevalier (ou les deux). » Qui sont les "
         "chevaliers ? Donne leurs lettres par ordre alphabétique séparées par des virgules sans espace, ou "
         "« aucun ».", txt(_chevaliers())),
        ("l-maisons", "Quatre maisons alignées sont numérotées de 1 à 4 de gauche à droite. Elles sont rouge, "
         "verte, bleue et jaune ; leurs habitants sont Alice, Bruno, Chloé et David ; chacun boit une boisson "
         "différente parmi thé, café, lait et eau. La maison verte est immédiatement à gauche de la bleue. La "
         "maison jaune est à une extrémité. Alice habite la maison rouge. David n'habite pas à côté d'Alice. Le "
         "buveur de café habite la maison verte. Bruno boit du thé. Chloé habite immédiatement à droite du buveur "
         "de lait. Le buveur d'eau habite la maison jaune. La maison verte n'est pas la maison 1. Qui boit de l'eau ? Donne seulement le prénom.", txt(_maisons())),
        ("l-course", "Six coureurs P, Q, R, S, T et U terminent une course sans ex æquo. P arrive après R mais "
         "avant Q. S arrive juste derrière T. T arrive avant R. U n'est ni premier ni dernier. U arrive "
         "juste devant P. R n'est pas premier. Qui arrive quatrième ? Donne seulement la lettre.", txt(_course())),
        # --- sorties Python piégeuses ---
        ("p-lambdas", "Qu'affiche ce programme Python ?\n```python\n" + PY_A + "\n```", txt(_python_sortie(PY_A))),
        ("p-classe", "Qu'affiche ce programme Python ?\n```python\n" + PY_B + "\n```", txt(_python_sortie(PY_B))),
        ("p-finally", "Qu'affiche ce programme Python ? Recopie la sortie exacte.\n```python\n" + PY_C + "\n```",
         txt(_python_sortie(PY_C))),
        # --- code à spécification exigeante ---
        ("c-lru", "Écris `lru(capacite, operations)` qui simule un cache LRU de capacité donnée (≥ 1). "
         "`operations` est une liste de tuples ('put', cle, valeur) ou ('get', cle). Un get renvoie la valeur ou "
         "-1 si absente, et compte comme un usage récent. Un put sur une clé existante met à jour la valeur et la "
         "rend la plus récente. Quand un put fait dépasser la capacité, on évince la clé utilisée le moins "
         "récemment. La fonction renvoie la liste des résultats des get, dans l'ordre.",
         code("lru", [cas(_ref_lru, 2, [("put", 1, 1), ("put", 2, 2), ("get", 1), ("put", 3, 3), ("get", 2),
                                        ("put", 4, 4), ("get", 1), ("get", 3), ("get", 4)]),
                      cas(_ref_lru, 1, [("put", "a", 1), ("put", "a", 2), ("get", "a"), ("put", "b", 3),
                                        ("get", "a"), ("get", "b")]),
                      cas(_ref_lru, 2, [("put", 1, 1), ("put", 2, 2), ("put", 1, 10), ("put", 3, 3), ("get", 2),
                                        ("get", 1), ("get", 3)]),
                      cas(_ref_lru, 3, [("get", 9)])])),
        ("c-calcul", "Écris `calcul(expr)` qui évalue une expression arithmétique donnée sous forme de chaîne : "
         "entiers positifs, opérateurs binaires + - * /, moins unaire, parenthèses, espaces éventuels, priorités "
         "usuelles et associativité à gauche. La division est exacte (rationnelle). Renvoie le résultat sous "
         "forme de chaîne : 'p' si c'est un entier, sinon 'p/q' irréductible avec q > 0 et le signe porté par p. "
         "Renvoie None en cas de division par zéro. N'utilise ni eval ni exec.",
         code("calcul", [cas(_ref_calcul, e) for e in
                         ["1 + 2 * 3", "(1 + 2) * 3", "7 / 2 - 1", "-(4 - 10) / 4", "2 - 3 - 4", "8 / 4 / 2",
                          "1 / (3 - 3)", "-2 * -3", "10 / 4 * 2 / 3", " 3*(2+(1-4)/6) "]])),
        ("c-dijkstra", "Écris `plus_court(graphe, depart, arrivee)`. `graphe` est un dict qui associe à chaque "
         "sommet (chaîne) la liste de ses arcs sortants sous forme de tuples (voisin, poids), poids entiers "
         "strictement positifs, graphe orienté. Renvoie le tuple (distance, chemin) où chemin est la liste des "
         "sommets de depart à arrivee inclus. S'il y a plusieurs plus courts chemins, renvoie celui dont la liste "
         "de sommets est la plus petite dans l'ordre lexicographique de Python. Renvoie None si arrivee est "
         "inaccessible. Si depart == arrivee, renvoie (0, [depart]).",
         code("plus_court", [cas(_ref_plus_court, G1, "A", "D"), cas(_ref_plus_court, G2, "s", "t"),
                             cas(_ref_plus_court, G3, "x", "z"), cas(_ref_plus_court, G4, "1", "5"),
                             cas(_ref_plus_court, G5, "a", "d"), cas(_ref_plus_court, G1, "B", "B")])),
        ("c-romain-strict", "Écris `lire_romain(s)` qui renvoie la valeur entière d'un nombre romain s'il est écrit "
         "sous la forme canonique standard (de 1 à 3999, notation soustractive usuelle : IV, IX, XL, XC, CD, CM, "
         "pas plus de trois symboles identiques consécutifs), et None pour toute chaîne qui n'est pas exactement "
         "une écriture canonique (par exemple 'IIII', 'VX', 'IC', 'MMMM', '' ou des minuscules).",
         code("lire_romain", [cas(_ref_romain, s) for s in
                              ["MCMXCIV", "IIII", "IV", "VX", "IC", "MMMCMXCIX", "MMMM", "", "XLIX", "IL", "DCD",
                               "xiv", "CMXC", "LL", "XCIX", "IXI"]])),
        ("c-topo", "Écris `ordre_topo(n, aretes)`. Les sommets sont 0..n-1 ; `aretes` est une liste de couples "
         "(a, b) signifiant que a doit précéder b. Renvoie, parmi tous les ordres topologiques, la liste la plus "
         "petite dans l'ordre lexicographique, ou None si le graphe contient un cycle.",
         code("ordre_topo", [cas(_ref_topo, 4, [(1, 0), (2, 0), (3, 1)]), cas(_ref_topo, 3, [(0, 1), (1, 2), (2, 0)]),
                             cas(_ref_topo, 5, []), cas(_ref_topo, 6, [(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1)]),
                             cas(_ref_topo, 4, [(3, 2), (2, 1), (1, 0)]), cas(_ref_topo, 2, [(0, 1), (0, 1)])])),
        ("c-csv", "Écris `lire_csv(texte)` qui découpe un texte CSV au sens de la RFC 4180 et renvoie une liste "
         "d'enregistrements, chacun une liste de chaînes. Séparateur virgule, fin de ligne '\\n'. Un champ peut "
         "être entre guillemets doubles ; il peut alors contenir des virgules, des sauts de ligne et des "
         "guillemets doublés (\"\" représente un guillemet). Un saut de ligne final ne crée pas d'enregistrement "
         "vide. N'importe pas le module csv.",
         code("lire_csv", [cas(_ref_csv, t) for t in [CSV1, CSV2, CSV3, CSV4]])),
        ("c-vendredi13", "Écris `vendredis13(debut, fin)` qui compte les vendredis 13 entre deux dates incluses, "
         "données en chaînes ISO 'AAAA-MM-JJ'.",
         code("vendredis13", [cas(_ref_vendredis, a, b) for a, b in
                              [("2026-01-01", "2026-12-31"), ("2000-01-01", "2030-12-31"), ("2026-02-13", "2026-02-13"),
                               ("2026-02-14", "2026-03-12"), ("1999-08-13", "1999-08-13")]])),
        ("c-planning", "Écris `planning(intervalles)` : chaque intervalle est un tuple (debut, fin, poids) "
         "d'entiers représentant [debut, fin) avec debut < fin et poids > 0. Deux intervalles sont compatibles "
         "s'ils ne se chevauchent pas (ils peuvent se toucher : [1,3) et [3,5) sont compatibles). Renvoie le "
         "poids total maximal d'un ensemble d'intervalles deux à deux compatibles (0 pour une liste vide).",
         code("planning", [cas(_ref_planning, l) for l in
                           [[(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)],
                            [], [(0, 10, 3), (0, 5, 2), (5, 10, 2)], [(1, 2, 1), (1, 2, 5), (2, 3, 1)],
                            [(3, 8, 9), (0, 4, 4), (7, 12, 6), (11, 13, 2), (4, 7, 3), (8, 11, 4)]]])),
        ("c-osa", "Écris `distance_osa(a, b)` qui calcule la distance d'édition « optimal string alignment » "
         "entre deux chaînes : insertion, suppression, substitution et transposition de deux caractères "
         "adjacents coûtent 1 chacune, avec la restriction qu'aucune sous-chaîne n'est modifiée plus d'une fois "
         "(ce n'est donc pas la distance de Damerau-Levenshtein non restreinte).",
         code("distance_osa", [cas(_ref_osa, a, b) for a, b in
                               [("CA", "ABC"), ("kitten", "sitting"), ("", "abc"), ("abcdef", "badcfe"),
                                ("ab", "ba"), ("abc", "abc"), ("algorithme", "logarithme")]])),
        ("c-lis", "Écris `sous_suite(seq)` qui renvoie, sous forme de liste, une sous-suite strictement croissante "
         "de longueur maximale de la liste d'entiers seq ; s'il y en a plusieurs, renvoie la plus petite dans "
         "l'ordre lexicographique de Python (comparaison de listes).",
         code("sous_suite", [cas(_ref_lis, s) for s in
                             [[3, 1, 2, 5, 4], [10, 9, 2, 5, 3, 7, 101, 18], [], [5, 5, 5], [2, 1],
                              [1, 6, 2, 7, 3, 8, 0, 9], [4, 10, 4, 3, 8, 9]]])),
    ]
    return T


if __name__ == "__main__":
    taches.main(source=tasks, prefixe="difficiles", budget=4096, reserve=2048, doc=__doc__)
