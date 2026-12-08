"""Mesure la génération sur le serveur Qwen local déjà lancé."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import requests


PROMPTS = [
    (
        "analyse",
        "Une association publie une lettre mensuelle avec trois bénévoles. "
        "Le premier rédige en quatre heures, le second vérifie en deux heures, "
        "le troisième met en page en trois heures. La vérification se fait après "
        "la rédaction et une première mise en page peut commencer dès qu'il y a "
        "un titre et un plan. Le plan est terminé après une heure de rédaction. "
        "Une erreur de chiffres repérée à la vérification impose une heure de reprise, "
        "mais peut être évitée en centralisant les chiffres avant la rédaction. "
        "La date limite est vendredi à midi et personne n'est disponible après 19 h. "
        "Propose deux horaires cohérents et compare leurs risques. "
        "Développe les hypothèses, les dépendances et la conduite à tenir en cas de retard.",
        True,
    ),
    (
        "code",
        "Écris un script Python complet en bibliothèque standard qui lit une liste "
        "de rendez-vous JSON avec un début, une fin et un titre. Il doit signaler tous "
        "les chevauchements, accepter les créneaux contigus, refuser une fin antérieure "
        "au début, distinguer les dates avec et sans fuseau horaire et retourner un code "
        "de sortie utile. Ajoute docstrings, annotation de types et un exemple d'entrée.",
        False,
    ),
]


def chat(session, url, prompt, thinking, count):
    response = session.post(
        f"{url}/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": thinking},
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": count,
            "ignore_eos": True,
            "cache_prompt": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    answer = response.json()
    return {
        "usage": answer["usage"],
        "timings": answer["timings"],
        "finish": answer["choices"][0]["finish_reason"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--tokens", type=int, default=160)
    options = parser.parse_args()
    if options.tokens < 1:
        parser.error("--tokens doit être positif")
    url = f"http://127.0.0.1:{options.port}"
    with requests.Session() as session:
        session.trust_env = False
        props = session.get(f"{url}/props", timeout=10)
        props.raise_for_status()
        props = props.json()
        slots = session.get(f"{url}/slots", timeout=10)
        slots.raise_for_status()
        if any(slot["is_processing"] for slot in slots.json()):
            parser.exit(1, "Le serveur traite une requête. Relancer quand il est libre.\n")
        chat(session, url, "Explique en deux phrases ce qu'est une sauvegarde.", False, 24)
        samples = {
            name: chat(session, url, prompt, thinking, options.tokens)
            for name, prompt, thinking in PROMPTS
        }
    count = sum(sample["usage"]["completion_tokens"] for sample in samples.values())
    seconds = sum(sample["timings"]["predicted_ms"] for sample in samples.values()) / 1000
    now = datetime.now(timezone.utc)
    result = {
        "timestamp_utc": now.isoformat(),
        "url": url,
        "build": props.get("build_info"),
        "model": props.get("model_path"),
        "context": props["default_generation_settings"]["n_ctx"],
        "requested_tokens_per_prompt": options.tokens,
        "tokens_per_second": count / seconds,
        "samples": samples,
    }
    directory = Path(__file__).resolve().parent.parent / "results"
    directory.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                     prefix=now.strftime("%Y%m%dT%H%M%SZ-"),
                                     suffix=".json", delete=False) as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(f"{count} jetons en {seconds:.2f} s de génération, {count / seconds:.2f} jetons/s")
    print(output.name)


if __name__ == "__main__":
    main()
