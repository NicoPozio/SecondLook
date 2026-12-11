"""SecondLook: login multibiometrico a step-up (volto e keystroke) guidato dall'SRR."""

from pathlib import Path

#Radice del repository: questo file sta in <radice>/src/secondlook/__init__.py.
#Serve a leggere i percorsi relativi del manifest qualunque sia la cartella da cui si lancia.
REPO_ROOT = Path(__file__).resolve().parents[2]