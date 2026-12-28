"""Unisce le raccolte dei tre pc in una sola cartella, con un manifest unico (Fase 4).

PERCHE'
    Ognuno ha raccolto i dati sul proprio pc. Gli script di valutazione invece vogliono
    UNA cartella e UN manifest (l'elenco di tutti i campioni). Questo script li prepara.

USO (dalla cartella SecondLook)
    uv run python tools/merge_collections.py            prima volta
    uv run python tools/merge_collections.py --rifai    per rifare tutto (es. dati corretti)

DA DOVE LEGGE (le sorgenti non vengono MAI modificate)
    data/own/                 la raccolta fatta su questo pc
    data/raccolta/*.zip       le raccolte degli altri; dentro contano solo i file del tipo
                              .../s11/1/face_01.jpg   e   .../s11/1/key_01.json

COSA SCRIVE
    data/own_all/<soggetto>/<sessione>/     copia identica di tutti i file
    data/own_all/manifest.csv               una riga per campione, stesse colonne di
                                            data/manifest.csv (split resta vuoto: la divisione
                                            tuning/test si decide dopo)

COSA CONTROLLA
    ERRORI (non scrive niente):  stesso soggetto in due raccolte, stesso file con due nomi,
                                 codice fuori dagli intervalli dei tre pc, JSON con
                                 un'etichetta diversa dalla cartella
    AVVISI (scrive lo stesso):   sessioni mancanti, foto o ripetizioni valide in meno,
                                 due sessioni nello stesso giorno

RITIRO DEL CONSENSO
    own_all e' una copia: si toglie il soggetto dalle sorgenti (own o zip) e si rilancia
    con --rifai.

MAPPA DELLE CHIAMATE
    main -> read_folder, read_zip -> collect -> check -> write_all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

from secondlook import REPO_ROOT
from secondlook.eval.datasets import write_manifest
from secondlook.keystroke.features import InvalidRepetition, extract_features

# Intervalli dei codici, decisi prima della raccolta: la postazione si ricava da qui,
# perche' nei JSON e' scritta in modi diversi ("pc_niccolo") o manca.
STATIONS = {"pc_leo": (1, 10), "pc_b": (11, 20), "pc_c": (21, 30)}
SESSIONS = ("1", "2")
N_FACES, N_VALID = 5, 10                 # quante foto e ripetizioni valide servono per sessione

# La fine del percorso: s11/1/face_01.jpg oppure s11/1/key_01.json. Tutto il resto si ignora.
SAMPLE = re.compile(r"(?:^|/)(s\d+)/(\d+)/(face_\d+\.jpg|key_\d+\.json)$")


def station_of(subject: str) -> str:
    """La postazione di un soggetto, dal suo codice.

    ESEMPIO : station_of("s07") -> "pc_leo";  station_of("s14") -> "pc_b"
    SOLLEVA : ValueError se il codice non appartiene a nessun pc (es. "s45")
    """
    n = int(subject[1:])
    for name, (first, last) in STATIONS.items():
        if first <= n <= last:
            return name
    raise ValueError(f"{subject}: codice fuori dagli intervalli {STATIONS}")


def read_folder(folder: Path) -> dict:
    """I campioni di una cartella: {(soggetto, sessione, file): contenuto in byte}."""
    out = {}
    for p in sorted(folder.rglob("*")):
        m = SAMPLE.search(p.relative_to(folder).as_posix())
        if m and p.is_file():
            out[m.groups()] = p.read_bytes()
    return out


def read_zip(path: Path) -> dict:
    """Come read_folder, ma da uno zip e senza estrarlo.

    ESEMPIO : "own - Copia/s11/1/face_01.jpg" -> chiave ("s11", "1", "face_01.jpg").
              Il nome della cartella esterna non conta.
    NOTA    : il percorso di uscita lo costruiamo noi dalla chiave, quindi uno zip con
              percorsi strani (es. "../..") non puo' scrivere fuori da own_all.
    """
    out = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            m = SAMPLE.search(info.filename.replace("\\", "/"))
            if m and not info.is_dir():
                out[m.groups()] = z.read(info)
    return out


def collect(sources: dict) -> tuple[dict, list[str]]:
    """Mette insieme le raccolte e cerca i conflitti.

    COME LO CALCOLA IL CODICE
        1. se un soggetto compare in due raccolte -> errore (due persone con lo stesso codice)
        2. l'impronta md5 di ogni file: due file con la stessa impronta sono identici -> errore

    INPUT       : sources = {nome raccolta: {chiave: byte}}
    RESTITUISCE : (tutti i campioni, lista degli errori)
    """
    samples, owner, errors, seen = {}, {}, [], {}
    for name, files in sources.items():
        for subject in sorted({k[0] for k in files}):
            if subject in owner:
                errors.append(f"{subject} e' sia in {owner[subject]} sia in {name}")
            owner.setdefault(subject, name)
        for key, content in files.items():
            digest = hashlib.md5(content).hexdigest()
            if digest in seen and seen[digest] != key:
                errors.append(f"{'/'.join(key)} e' identico a {'/'.join(seen[digest])}")
            seen.setdefault(digest, key)
            samples.setdefault(key, content)
    return samples, errors


def check(samples: dict) -> tuple[list[str], list[str], list[dict]]:
    """Controlla il contenuto, persona per persona.

    COME LO CALCOLA IL CODICE
        per ogni soggetto e sessione: conta le foto e le ripetizioni valide (l'app le ha
        segnate valide E extract_features riesce a calcolare i 91 tempi), e legge il giorno

    RESTITUISCE : (errori, avvisi, riassunto con una riga per soggetto e sessione)
    """
    errors, warnings, summary = [], [], []
    for subject in sorted({k[0] for k in samples}):
        try:
            station = station_of(subject)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        found = sorted({k[1] for k in samples if k[0] == subject})
        if tuple(found) != SESSIONS:
            warnings.append(f"{subject}: sessioni trovate {found}, attese {list(SESSIONS)}")
        days = {}
        for session in found:
            files = {k[2]: v for k, v in samples.items() if k[:2] == (subject, session)}
            faces = sum(name.startswith("face") for name in files)
            typed = valid = 0
            for name, content in sorted(files.items()):
                if not name.startswith("key"):
                    continue
                rec = json.loads(content.decode("utf-8"))
                typed += 1
                days[session] = rec.get("recorded_at", "")[:10]
                if (rec["subject_id"], str(rec["session"])) != (subject, session):
                    errors.append(f"{subject}/{session}/{name}: dentro c'e' scritto "
                                  f"{rec['subject_id']} sessione {rec['session']}")
                if rec.get("valid", True):
                    try:
                        extract_features(rec["events"])
                        valid += 1
                    except InvalidRepetition as exc:
                        warnings.append(f"{subject}/{session}/{name}: segnata valida, ma {exc}")
            if faces < N_FACES or valid < N_VALID:
                warnings.append(f"{subject} sessione {session}: {faces} foto e {valid} valide "
                                f"(attese {N_FACES} e {N_VALID})")
            summary.append({"subject": subject, "session": session, "station": station,
                            "faces": faces, "typed": typed, "valid": valid,
                            "day": days.get(session, "")})
        if len(days) == 2 and len(set(days.values())) == 1:
            warnings.append(f"{subject}: le due sessioni sono dello stesso giorno")
    return errors, warnings, summary


def write_all(samples: dict, out: Path, root: Path) -> list[dict]:
    """Copia i file in out e scrive il manifest. Restituisce le righe del manifest.

    ESEMPIO di riga:
        s11,own,1,face,s11_1_face_01,data/own_all/s11/1/face_01.jpg,,pc_b
    """
    rows = []
    for (subject, session, name), content in sorted(samples.items()):
        path = out / subject / session / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        rows.append({"subject_id": subject, "source": "own", "session": session,
                     "trait": "face" if name.startswith("face") else "keystroke",
                     "sample_id": f"{subject}_{session}_{Path(name).stem}",
                     "path": path.relative_to(root).as_posix(),
                     "split": "", "station": station_of(subject)})
    write_manifest(rows, out / "manifest.csv")
    return rows


def main(argv: list[str] | None = None, root: Path = REPO_ROOT) -> int:
    """Legge, controlla, scrive. Restituisce 0 se e' andata bene, 1 altrimenti."""
    ap = argparse.ArgumentParser(description="Unisce le raccolte dei tre pc")
    ap.add_argument("--rifai", action="store_true", help="cancella own_all e lo ricrea")
    args = ap.parse_args(argv)
    data = root / "data"
    out = data / "own_all"

    if out.exists() and not args.rifai:
        print(f"{out} esiste gia': per rifarla usa --rifai")
        return 1
    sources = {"data/own": read_folder(data / "own")} if (data / "own").is_dir() else {}
    for z in sorted((data / "raccolta").glob("*.zip")):
        sources[z.name] = read_zip(z)
    for name, files in sources.items():
        print(f"{name}: {len({k[0] for k in files})} persone, {len(files)} file")

    samples, errors = collect(sources)
    if not samples:
        print("Nessun campione trovato in data/own e data/raccolta")
        return 1
    more, warnings, summary = check(samples)
    errors += more
    if errors:
        print("\nERRORI, non ho scritto niente:")
        print("\n".join(f"  - {e}" for e in errors))
        return 1

    if out.exists():                     # si cancella solo dopo che i controlli sono passati
        shutil.rmtree(out)
    rows = write_all(samples, out, root)

    print("\nsoggetto  pc      sessione  giorno      foto  valide/scritte")
    for s in summary:
        print(f"{s['subject']:<9} {s['station']:<7} {s['session']:<9} {s['day']:<11} "
              f"{s['faces']:<5} {s['valid']}/{s['typed']}")
    if warnings:
        print("\nAVVISI:")
        print("\n".join(f"  - {w}" for w in warnings))
    print(f"\n{len({s['subject'] for s in summary})} persone, "
          f"{sum(s['faces'] for s in summary)} foto, "
          f"{sum(s['valid'] for s in summary)} ripetizioni valide")
    print(f"scritte {len(rows)} righe in {out / 'manifest.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
