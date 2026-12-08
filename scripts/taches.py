"""Banc de tâches vérifiables pour comparer des quants (phase 2 du plan).

Chaque tâche a une réponse attendue calculée en Python (pas recopiée à la main) ou des
tests unitaires exécutés dans un sous-processus isolé. Décodage glouton, même budget de
raisonnement pour tous les candidats. Une exécution par tâche.

    python scripts/taches.py --modele iq2xxs
"""
import argparse
from datetime import datetime, date, timedelta, timezone
from fractions import Fraction
import itertools
import json
import math
import re
import subprocess
import sys
import tempfile
import time

import requests

import banc
import campagne
from campagne import ROOT, save

FIN = ("\nTermine ta réponse par une dernière ligne de la forme exacte "
       "« RÉPONSE: <valeur> », sans rien après.")
CODE = ("\nDonne uniquement la fonction Python complète (bibliothèque standard seulement) "
        "dans un bloc ```python.")


def num(x):
    return ("num", x)


def txt(x):
    return ("txt", x)


def code(fn, tests):
    return ("code", fn, tests)


# ---------- réponses calculées ----------
def _copie():
    t, done, size = 0.0, 0, 18000
    while done < size:
        chunk = min(3000, size - done)
        t += chunk / 80
        done += chunk
        if done < size:
            t += 4
    return t


def _stock():
    s = 18
    for day in range(1, 5):
        d = 7 if day != 4 else (14 if s >= 14 else 0)
        s = s - d + 4
    return s


def _intervalles():
    iv = {"A": (1, 5), "B": (5, 9), "C": (3, 6), "D": (5, 7), "E": (7, 8)}
    return sum(1 for a, b in itertools.combinations(iv.values(), 2) if min(a[1], b[1]) - max(a[0], b[0]) > 0)


def _files():
    out = []
    for p in itertools.permutations("JKLM"):
        s = "".join(p)
        if s.index("K") < s.index("J") and s.index("L") == s.index("M") + 1 and s.index("J") - s.index("K") == 2:
            out.append(s)
    return len(out)


def _escalier(n):
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _jours():
    return (date(2027, 3, 1) - date(2026, 11, 17)).days


def _jour_semaine():
    noms = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
    return noms[(date(2026, 12, 6) + timedelta(days=100)).weekday()]


def _interets():
    return round(10000 * (1 + 0.03 / 12) ** 24, 2)


def _proba():
    # deux dés, somme >= 9 sachant qu'au moins un 6
    tot = [(a, b) for a in range(1, 7) for b in range(1, 7) if 6 in (a, b)]
    ok = [x for x in tot if sum(x) >= 9]
    f = Fraction(len(ok), len(tot))
    return f"{f.numerator}/{f.denominator}"


def _mots():
    return sum(1 for p in set(itertools.permutations("MISSISSIPPI"[:6])))


def _robinets():
    # A remplit en 6 h, B en 4 h, C vide en 12 h ; tous ouverts
    return 1 / (Fraction(1, 6) + Fraction(1, 4) - Fraction(1, 12))


def _chemins():
    # grille 5x4 de déplacements droite/haut, case (2,2) interdite
    W, H = 5, 4
    grid = [[0] * (H + 1) for _ in range(W + 1)]
    for x in range(W + 1):
        for y in range(H + 1):
            if (x, y) == (2, 2):
                continue
            grid[x][y] = 1 if x == 0 and y == 0 else (grid[x - 1][y] if x else 0) + (grid[x][y - 1] if y else 0)
    return grid[W][H]


def _diviseurs():
    return sum(1 for k in range(1, 1001) if k % 6 == 0 and k % 4 != 0)


def _python_sortie(src):
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, {})
    return buf.getvalue().strip()


PY1 = "x=[1,2,3]\ny=x\nx=x+[4]\ny.append(5)\nprint(len(x)+len(y))"
PY2 = "d={}\nfor i,c in enumerate('banane'):\n    d[c]=d.get(c,0)+i\nprint(sorted(d.items())[0][1]+d['n'])"
PY3 = "def f(n, acc=[]):\n    acc.append(n)\n    return sum(acc)\nprint(f(1)+f(2)+f(3))"
PY4 = "s='abcdef'\nprint(s[::-2]+s[1:4:2])"
PY5 = "import itertools\nprint(sum(1 for p in itertools.combinations(range(6),3) if sum(p)%2==0))"

TEXTE = ("Compte rendu de la réunion du 14 mars. Présents : Mme Ferrand (présidente), M. Okafor (trésorier), "
         "Mme Lindqvist, M. Barre. Le trésorier annonce un solde de 4 380 € au 1er mars, après paiement de la "
         "salle (650 €). La subvention municipale de 1 200 € est attendue pour avril mais n'est pas encore "
         "versée. Mme Lindqvist propose d'acheter un vidéoprojecteur à 540 € ; la décision est reportée à la "
         "prochaine réunion faute de quorum sur ce point, M. Barre ayant dû partir à 19 h 40. La date de la "
         "fête annuelle est fixée au samedi 21 juin ; Mme Ferrand se charge de la déclaration en mairie. "
         "Prochaine réunion : le 11 avril à 18 h 30.")


def tasks():
    T = [
        # --- maths appliquées ---
        ("copie", "On transfère 18 Go décimaux (18 000 Mo). Source 80 Mo/s, destination 150 Mo/s. Après chaque "
         "tranche complète de 3 Go, sauf la dernière, pause de 4 secondes. Durée totale en secondes ?", num(_copie())),
        ("stock", "Stock initial 18. Chaque matin on livre 7 pièces, chaque soir on en reçoit 4. Le matin du 4e jour "
         "la livraison est doublée si le stock disponible le permet, sinon elle est annulée. Combien reste-t-il "
         "après la réception du soir du 4e jour ?", num(_stock())),
        ("interets", "10 000 € placés à 3 % par an, intérêts composés mensuellement (taux mensuel 3 %/12), pendant "
         "24 mois. Montant final en euros arrondi au centime ?", num(_interets())),
        ("robinets", "Un robinet A remplit une cuve en 6 h, un robinet B en 4 h, une fuite C la vide en 12 h. Tout "
         "est ouvert en même temps sur une cuve vide. En combien d'heures est-elle pleine ?", num(float(_robinets()))),
        ("vitesse", "Un train part à 8 h 10 à 96 km/h. Un second part du même point à 8 h 55 dans la même direction "
         "à 132 km/h. À quelle distance du départ (en km) le second rattrape-t-il le premier ?",
         num(96 * (45 / 60) * 132 / (132 - 96))),
        ("remise", "Un article coûte 80 €. On applique une remise de 25 %, puis une hausse de 20 % sur le nouveau "
         "prix, puis une remise de 10 %. Prix final en euros ?", num(80 * 0.75 * 1.2 * 0.9)),
        ("moyenne", "Un élève a 12, 15 et 9 avec des coefficients 2, 3 et 1. Quelle note minimale doit-il avoir à un "
         "quatrième devoir de coefficient 4 pour obtenir exactement 14 de moyenne générale ?",
         num((14 * 10 - (12 * 2 + 15 * 3 + 9 * 1)) / 4)),
        ("jours", "Combien de jours séparent le 17 novembre 2026 du 1er mars 2027 (le 1er mars exclu du décompte, "
         "c'est-à-dire la différence de dates) ?", num(_jours())),
        ("semaine", "Le 6 décembre 2026 est un dimanche. Quel jour de la semaine sera-t-on 100 jours plus tard ? "
         "Réponds par le nom du jour en minuscules.", txt(_jour_semaine())),
        ("melange", "On mélange 3 L de sirop à 40 % de sucre avec 5 L à 16 %. Quel pourcentage de sucre ?",
         num((3 * 40 + 5 * 16) / 8)),
        # --- logique et dénombrement ---
        ("intervalles", "Créneaux semi-ouverts [début,fin) : A(1,5), B(5,9), C(3,6), D(5,7), E(7,8). Combien de "
         "paires distinctes ont une intersection de durée strictement positive ?", num(_intervalles())),
        ("files", "Quatre colis J,K,L,M forment une file. K précède J. L est immédiatement après M. Il y a exactement "
         "un colis entre K et J. Combien de files sont possibles ?", num(_files())),
        ("escalier", "On monte un escalier de 12 marches en faisant des pas de 1 ou 2 marches. Combien de façons "
         "différentes ?", num(_escalier(12))),
        ("anagrammes", "Combien d'arrangements distincts des lettres du mot MISSIS (6 lettres) existe-t-il ?",
         num(_mots())),
        ("proba", "On lance deux dés équilibrés. Sachant qu'au moins un dé montre 6, quelle est la probabilité que la "
         "somme soit au moins 9 ? Donne une fraction irréductible a/b.", txt(_proba())),
        ("chemins", "Sur une grille, on part de (0,0) pour aller en (5,4) en ne faisant que des pas +1 en x ou +1 en "
         "y. Le point (2,2) est interdit. Combien de chemins ?", num(_chemins())),
        ("multiples", "Combien d'entiers entre 1 et 1000 sont multiples de 6 mais pas de 4 ?", num(_diviseurs())),
        ("menteurs", "Trois personnes : A dit « B ment », B dit « C ment », C dit « A et B mentent ». Chacun dit "
         "toujours vrai ou toujours faux. Qui dit vrai ? Donne les lettres en ordre alphabétique sans séparateur.",
         txt("B")),
        ("horloge", "Quel est le plus petit angle, en degrés, entre les aiguilles d'une horloge à 14 h 48 ?",
         num(abs(30 * 14 % 360 + 0.5 * 48 - 6 * 48) if abs(30 * 2 + 0.5 * 48 - 6 * 48) <= 180 else
             360 - abs(30 * 2 + 0.5 * 48 - 6 * 48))),
        ("tournoi", "Un tournoi à élimination directe réunit 37 équipes (des exemptions sont possibles). Combien de "
         "matchs faut-il jouer pour désigner le vainqueur ?", num(36)),
        # --- prédiction de sortie Python ---
        ("py-alias", f"Qu'affiche ce programme Python ?\n```python\n{PY1}\n```", txt(_python_sortie(PY1))),
        ("py-dict", f"Qu'affiche ce programme Python ?\n```python\n{PY2}\n```", txt(_python_sortie(PY2))),
        ("py-defaut", f"Qu'affiche ce programme Python ?\n```python\n{PY3}\n```", txt(_python_sortie(PY3))),
        ("py-slice", f"Qu'affiche ce programme Python ?\n```python\n{PY4}\n```", txt(_python_sortie(PY4))),
        ("py-comb", f"Qu'affiche ce programme Python ?\n```python\n{PY5}\n```", txt(_python_sortie(PY5))),
        # --- lecture d'un texte français ---
        ("cr-solde", TEXTE + "\n\nQuel était le solde en euros au 1er mars, selon le trésorier ?", num(4380)),
        ("cr-avant", TEXTE + "\n\nQuel aurait été le solde en euros au 1er mars sans le paiement de la salle ?",
         num(5030)),
        ("cr-quorum", TEXTE + "\n\nQui a dû partir avant la fin ? Réponds par le nom de famille seul.", txt("Barre")),
        ("cr-date", TEXTE + "\n\nQuelle est la date de la prochaine réunion ? Réponds au format JJ/MM.",
         txt("11/04")),
        ("cr-decision", TEXTE + "\n\nL'achat du vidéoprojecteur a-t-il été voté ? Réponds oui ou non.", txt("non")),
        ("cr-total", TEXTE + "\n\nSi la subvention est versée et le vidéoprojecteur acheté, sans autre mouvement, "
         "quel sera le solde en euros ?", num(4380 + 1200 - 540)),
        # --- code (tests exécutés) ---
        ("c-chevauch", "Écris `fusion(intervalles)` qui prend une liste de paires [début, fin] (entiers, fin > début) "
         "et renvoie la liste triée des intervalles fusionnés ; deux intervalles qui se touchent ([1,3] et [3,5]) "
         "sont fusionnés.",
         code("fusion", [("[[1,3],[2,6],[8,10],[15,18]]", [[1, 6], [8, 10], [15, 18]]), ("[[1,4],[4,5]]", [[1, 5]]),
                         ("[]", []), ("[[5,6],[1,2]]", [[1, 2], [5, 6]]), ("[[1,10],[2,3],[4,5]]", [[1, 10]])])),
        ("c-romain", "Écris `romain(n)` qui convertit un entier 1 ≤ n ≤ 3999 en chiffres romains (notation "
         "soustractive standard).",
         code("romain", [("1994", "MCMXCIV"), ("4", "IV"), ("3999", "MMMCMXCIX"), ("58", "LVIII"), ("40", "XL")])),
        ("c-parenth", "Écris `equilibre(s)` qui renvoie True si les délimiteurs ()[]{} de la chaîne s sont "
         "correctement équilibrés et imbriqués (les autres caractères sont ignorés), False sinon.",
         code("equilibre", [("'([]{a})'", True), ("'(]'", False), ("''", True), ("'(('", False), ("'{[()()]}x'", True),
                            ("')('", False)])),
        ("c-rle", "Écris `rle(s)` qui encode une chaîne en run-length : chaque suite de caractères identiques devient "
         "le caractère suivi du nombre de répétitions (même 1). Exemple : 'aaab' -> 'a3b1'.",
         code("rle", [("'aaab'", "a3b1"), ("''", ""), ("'abc'", "a1b1c1"), ("'zzzzzzzzzzzz'", "z12")])),
        ("c-premiers", "Écris `premiers(n)` qui renvoie la liste croissante des nombres premiers strictement "
         "inférieurs à n.",
         code("premiers", [("10", [2, 3, 5, 7]), ("2", []), ("0", []), ("30", [2, 3, 5, 7, 11, 13, 17, 19, 23, 29])])),
        ("c-anagr", "Écris `groupes(mots)` qui regroupe les anagrammes : renvoie une liste de listes, chaque groupe "
         "trié alphabétiquement, et les groupes triés par leur premier élément.",
         code("groupes", [("['chien','niche','chine','rat','art','tar','x']",
                           [["art", "rat", "tar"], ["chien", "chine", "niche"], ["x"]]), ("[]", [])])),
        ("c-lru", "Écris `lru(capacite, operations)` qui simule un cache LRU. operations est une liste de tuples "
         "('get', cle) ou ('put', cle, valeur). Renvoie la liste des résultats des 'get' (None si absente). Un "
         "'get' réussi rend la clé la plus récente ; un 'put' sur une clé existante la met à jour et la rend la "
         "plus récente.",
         code("lru", [("2, [('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('put',4,4),('get',1),"
                       "('get',3),('get',4)]", [1, None, None, 3, 4]),
                      ("1, [('put','a',1),('put','a',2),('get','a')]", [2])])),
        ("c-base", "Écris `en_base(n, b)` qui renvoie l'écriture de l'entier n ≥ 0 en base 2 ≤ b ≤ 36 sous forme de "
         "chaîne, chiffres 0-9 puis lettres minuscules a-z.",
         code("en_base", [("255, 16", "ff"), ("0, 2", "0"), ("10, 2", "1010"), ("35, 36", "z"), ("36, 36", "10")])),
        ("c-dijkstra", "Écris `plus_court(graphe, depart, arrivee)` : graphe est un dict {noeud: [(voisin, poids), "
         "...]} (poids positifs, graphe orienté). Renvoie la distance minimale, ou None si inatteignable.",
         code("plus_court", [("{'a':[('b',1),('c',4)],'b':[('c',2),('d',5)],'c':[('d',1)],'d':[]}, 'a', 'd'", 4),
                             ("{'a':[('b',1)],'b':[]}, 'b', 'a'", None), ("{'a':[]}, 'a', 'a'", 0)])),
        ("c-iso", "Écris `semaine_iso(annee, mois, jour)` qui renvoie le numéro de semaine ISO 8601 de la date.",
         code("semaine_iso", [("2026, 12, 6", 49), ("2027, 1, 1", 53), ("2024, 12, 30", 1), ("2026, 1, 5", 2)])),
        ("c-matrice", "Écris `spirale(m)` qui renvoie la liste des éléments d'une matrice (liste de listes, "
         "rectangulaire, éventuellement vide) parcourue en spirale dans le sens horaire depuis le coin haut gauche.",
         code("spirale", [("[[1,2,3],[4,5,6],[7,8,9]]", [1, 2, 3, 6, 9, 8, 7, 4, 5]), ("[]", []),
                          ("[[1,2,3,4]]", [1, 2, 3, 4]), ("[[1],[2],[3]]", [1, 2, 3]),
                          ("[[1,2],[3,4],[5,6]]", [1, 2, 4, 6, 5, 3])])),
        ("c-csv", "Écris `somme_colonne(texte, nom)` : texte est un CSV avec en-tête, séparateur ';', décimales avec "
         "virgule, champs éventuellement entre guillemets doubles. Renvoie la somme (float) de la colonne nom, en "
         "ignorant les cellules vides.",
         code("somme_colonne", [("'a;b\\n1,5;x\\n2;y\\n;z', 'a'", 3.5),
                                ("'n;\"v\"\\n\"p;q\";\"10,25\"\\nr;0,75', 'v'", 11.0)])),
        # --- consignes et format ---
        ("f-liste", "Donne les cinq premiers nombres premiers supérieurs à 50, séparés par des virgules sans espace, "
         "par ordre croissant.", txt("53,59,61,67,71")),
        ("f-tri", "Trie ces mots par ordre alphabétique français (sans tenir compte des accents ni de la casse) et "
         "donne-les séparés par une virgule sans espace : poire, Éclair, abricot, école, banane.",
         txt("abricot,banane,Éclair,école,poire")),
        ("f-compte", "Combien de fois la lettre « e » (sans accent, minuscule) apparaît-elle dans la phrase : "
         "« les enfants regardent les étoiles depuis le belvédère » ?",
         num("les enfants regardent les étoiles depuis le belvédère".count("e"))),
        ("f-hex", "Convertis le nombre décimal 48879 en hexadécimal majuscule, sans préfixe.", txt("BEEF")),
        ("f-unites", "Combien de secondes dans 3 jours, 7 heures et 15 minutes ?", num(3 * 86400 + 7 * 3600 + 15 * 60)),
        ("f-chiffres", "Quelle est la somme des chiffres de 2 puissance 30 ?", num(sum(map(int, str(2 ** 30))))),
        ("f-sigma", "Calcule la somme des k² pour k allant de 1 à 40.", num(sum(k * k for k in range(1, 41)))),
        ("f-pgcd", "Quel est le PPCM de 84, 90 et 126 ?", num(math.lcm(84, 90, 126))),
    ]
    return T


# ---------- vérification ----------
def last_answer(content):
    m = re.findall(r"R[ÉE]PONSE\s*:\s*(.+)", content)
    return m[-1].strip().strip("`*«» .") if m else None


def as_number(s):
    s = s.replace("\u202f", "").replace("\xa0", "").replace(" ", "")
    s = re.sub(r"(€|km|h|heures?|jours?|secondes?|s|%|°|degrés)$", "", s)
    if "/" in s:
        a, b = s.split("/", 1)
        return float(Fraction(a.replace(",", ".")) / Fraction(b.replace(",", ".")))
    if s.count(",") == 1 and s.count(".") == 0:
        s = s.replace(",", ".")
    s = s.replace(",", "")
    return float(s)


def check(kind, content):
    if kind[0] == "code":
        _, fn, tests = kind
        blocks = re.findall(r"```(?:python)?\n(.*?)```", content, re.S)
        if not blocks:
            return False, "pas de bloc"
        src = blocks[-1]
        harness = src + "\n\nimport json\n_res=[]\n"
        for args, _exp in tests:
            harness += f"try:\n    _res.append(repr({fn}({args})))\nexcept Exception as e:\n    _res.append('EXC '+repr(e))\n"
        harness += "print(json.dumps(_res))\n"
        with tempfile.TemporaryDirectory() as d:
            try:
                out = subprocess.run([sys.executable, "-I", "-c", harness], cwd=d, capture_output=True,
                                     text=True, timeout=15)
                got = json.loads(out.stdout.strip().splitlines()[-1])
            except Exception as e:
                return False, f"exécution: {e!r}"
        fails = [(a, g, repr(e)) for (a, e), g in zip(tests, got) if g != repr(e)]
        return not fails, fails[:2]
    ans = last_answer(content)
    if ans is None:
        return False, "pas de RÉPONSE"
    if kind[0] == "num":
        try:
            v = as_number(ans)
        except Exception:
            return False, ans
        exp = kind[1]
        return math.isclose(v, exp, rel_tol=1e-3, abs_tol=0.011), ans
    return ans.lower() == str(kind[1]).lower(), ans


def main(source=None, prefixe="taches", budget=2048, reserve=1024, doc=None):
    parser = argparse.ArgumentParser(description=doc or __doc__)
    parser.add_argument("--modele", default="iq2xxs", choices=banc.MODELS)
    parser.add_argument("--surcharges", default="", help="surcharges de flags comme banc.py")
    parser.add_argument("--budget", type=int, default=budget)
    parser.add_argument("--seulement", nargs="*", help="noms de tâches")
    parser.add_argument("--verifier", action="store_true", help="affiche les réponses attendues et sort")
    args = parser.parse_args()
    T = (source or tasks)()
    if args.seulement:
        T = [t for t in T if t[0] in args.seulement]
    if args.verifier:
        for name, _p, kind in T:
            print(name, kind if kind[0] != "code" else (kind[1], len(kind[2]), "tests"))
        print(len(T), "tâches")
        return
    directory = ROOT / "results" / datetime.now(timezone.utc).strftime(f"{prefixe}-{args.modele}-%Y%m%dT%H%M%SZ")
    directory.mkdir()
    flags = banc.flags(args.surcharges + f" --reasoning-budget {args.budget}")
    score, rows = 0, []
    with requests.Session() as session:
        session.trust_env = False
        with campagne.server(banc.SOURCE, directory, "serveur", flags, session, model=banc.MODELS[args.modele]):
            for name, prompt, kind in T:
                suffix = CODE if kind[0] == "code" else FIN
                t0 = time.monotonic()
                r = session.post(campagne.URL + "/v1/chat/completions", json={
                    "messages": [{"role": "user", "content": prompt + suffix}], "temperature": 0, "seed": 42,
                    "cache_prompt": False, "max_tokens": args.budget + reserve,
                    "chat_template_kwargs": {"enable_thinking": True}}, timeout=1800)
                r.raise_for_status()
                raw = r.json()
                content = raw["choices"][0]["message"].get("content") or ""
                ok, detail = check(kind, content)
                score += ok
                row = {"tache": name, "correct": ok, "detail": str(detail), "secondes": round(time.monotonic() - t0, 1),
                       "jetons": raw["usage"]["completion_tokens"], "fin": raw["choices"][0]["finish_reason"]}
                rows.append(row)
                save(directory / f"{name}.json", {**row, "prompt": prompt, "attendu": str(kind), "raw": raw})
                print(name, ok, row["secondes"], row["jetons"], str(detail)[:80], flush=True)
    synth = {"modele": args.modele, "score": score, "total": len(T), "budget": args.budget,
             "secondes_mediane": sorted(r["secondes"] for r in rows)[len(rows) // 2], "taches": rows}
    save(directory / "synthese.json", synth)
    print(f"{args.modele}: {score}/{len(T)}")
    print(directory)


if __name__ == "__main__":
    main()
