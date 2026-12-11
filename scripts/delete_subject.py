"""Cancella tutti i dati raccolti di un soggetto (ritiro del consenso).
Toglie data/own/<soggetto>/ (foto e keystroke di entrambe le sessioni), le righe
del database SQLite e quelle di data/manifest.csv. 

    uv run python scripts/delete_subject.py s07          # chiede conferma
    uv run python scripts/delete_subject.py s07 --yes    # senza conferma
"""
import argparse

from secondlook.app import storage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("subject_id", help="codice del soggetto, es. s07")
    parser.add_argument("--yes", action="store_true", help="non chiedere conferma")
    args = parser.parse_args()

    errore = storage.check_format(args.subject_id)
    if errore:
        parser.error(errore)
    storage.init()                                  # serve data/station.json, come per il server
    folder = storage.OWN / args.subject_id
    if not folder.exists():
        print(f"Nessuna cartella per {args.subject_id} in {storage.OWN}: pulisco solo database e manifest.")
    if not args.yes:
        answer = input(f"Cancellare definitivamente tutti i dati di {args.subject_id}? [s/N] ")
        if answer.strip().lower() not in ("s", "si", "sì", "y", "yes"):
            print("Annullato.")
            return
    removed = storage.delete_subject(args.subject_id)
    print(f"Cancellati i dati di {args.subject_id}: {removed} campioni tolti dal manifest.")


if __name__ == "__main__":
    main()