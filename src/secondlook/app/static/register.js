"use strict";
// Registrazione dal vivo: consenso -> 5 foto -> 2 frasi di prova + 10 valide -> la persona e' in gallery.
// I controlli (volto trovato, stessa persona, frase giusta) li fa il server.

const POSE = [            // le stesse della raccolta
  "Guarda dritto verso la webcam.",
  "Guarda dritto, con un leggero sorriso.",
  "Ruota la testa un poco a sinistra.",
  "Ruota la testa un poco a destra.",
  "Guarda dritto, espressione neutra.",
];
const N_PROVA = 2;        // le prime frasi servono a prendere confidenza e non si mandano

let base = "";            // indirizzo di questa registrazione
let quante = {};          // quante foto e quante frasi servono (lo dice il server)
let nFoto = 0, nProve = 0, nFrasi = 0;

function mostraSolo(id) {
  for (const x of ["consenso", "foto", "doppio", "frasi", "fatto"]) $(x).hidden = x !== id;
}

function fermo(err) {
  // Registrazione scaduta: si ricarica la pagina. Altri errori: si mostra il motivo e si riprova.
  messaggio(err.message + (err.stato === 410 ? " (ricarica la pagina)" : ""), true);
}

// ---------- 1. consenso ----------
$("accetto").addEventListener("change", () => { $("inizia").disabled = !$("accetto").checked; });
$("inizia").addEventListener("click", async () => {
  try {
    await accendiWebcam($("video"));
  } catch (err) {
    return messaggio("Webcam non disponibile: " + err.message, true);
  }
  try {
    quante = await manda("/api/demo/register", json({ consent: true }));
  } catch (err) {
    return fermo(err);
  }
  base = "/api/demo/register/" + quante.id;
  $("elenco").hidden = true;
  messaggio("");
  prossimaFoto();
});

// ---------- 2. foto ----------
function prossimaFoto() {
  if (nFoto >= quante.photos) return iniziaFrasi();
  mostraSolo("foto");
  $("posa").textContent = POSE[nFoto % POSE.length];
  $("conta-foto").textContent = `Foto ${nFoto + 1} di ${quante.photos}`;
}

$("scatta").addEventListener("click", async () => {
  $("scatta").disabled = true;
  const fd = new FormData();
  fd.append("file", await scatta($("video"), $("scatto")), "foto.jpg");
  $("video").hidden = true;                          // si vede la foto scattata mentre il server la analizza
  $("scatto").hidden = false;
  messaggio("Controllo la foto… (qualche secondo)");
  let r = null;
  try {
    r = await manda(base + "/photo", { body: fd });
    messaggio("");
  } catch (err) {
    fermo(err);
  }
  $("video").hidden = false;
  $("scatto").hidden = true;
  $("scatto").width = 0;                             // la foto non resta neanche nella pagina
  $("scatta").disabled = false;
  if (r === null) return;
  nFoto = r.photos;
  if (r.similar) {
    $("vecchio").textContent = r.similar;
    return mostraSolo("doppio");
  }
  prossimaFoto();
});

$("sono-io").addEventListener("click", async () => {
  try {
    await manda(base + "/replaces");
  } catch (err) {
    return fermo(err);
  }
  prossimaFoto();
});
$("non-io").addEventListener("click", prossimaFoto);

// ---------- 3. frasi ----------
const campo = $("campo");
const azzera = ascoltaFrase(campo, mandaFrase);

function contaFrasi() {
  $("conta-frasi").textContent = nProve < N_PROVA
    ? `Prova ${nProve + 1} di ${N_PROVA}: non viene salvata`
    : `Frase ${nFrasi + 1} di ${quante.phrases}`;
}

function iniziaFrasi() {
  $("video").srcObject.getTracks().forEach((t) => t.stop());     // la webcam non serve piu'
  mostraSolo("frasi");
  contaFrasi();
  azzera();
  campo.focus();
}

async function mandaFrase(eventi) {
  if (nProve < N_PROVA) {
    nProve++;
    contaFrasi();
    return azzera();
  }
  campo.disabled = true;                             // un Invio di troppo mescolerebbe due frasi
  try {
    const r = await manda(base + "/phrase", json({ events: eventi }));
    messaggio("");
    if (r.code) {
      mostraSolo("fatto");
      $("esito").textContent = `✓ Registrazione completata: sei ${r.code}`;
      return elenco();
    }
    nFrasi = r.phrases;
  } catch (err) {
    if (err.stato === 422) messaggio("C'era un errore nella frase: riscrivila.", true);
    else fermo(err);
  }
  contaFrasi();
  azzera();
  campo.disabled = false;
  campo.focus();
}

// ---------- Elenco e cancellazione ----------
async function elenco() {
  const lista = await (await fetch("/api/demo/users")).json();
  $("elenco").hidden = lista.length === 0;
  $("registrati").replaceChildren(...lista.map((u) => {
    const riga = document.createElement("div"), testo = document.createElement("span"), via = document.createElement("button");
    riga.className = "riga";
    testo.textContent = `${u.code}, ${u.created}` + (u.replaces ? `, al posto di ${u.replaces.replaceAll(" ", " e ")}` : "");
    via.textContent = "Cancella";
    via.addEventListener("click", async () => {
      if (via.dataset.sicuro !== "si") {             // primo clic: chiede conferma nel bottone stesso
        via.dataset.sicuro = "si";
        via.textContent = "Cancello davvero?";
        return;
      }
      try {
        await manda("/api/demo/users/" + u.code, { method: "DELETE" });
        messaggio(`${u.code} cancellato.`);
      } catch (err) {
        fermo(err);
      }
      elenco();
    });
    riga.append(testo, via);
    return riga;
  }));
}

async function avvia() {
  try {
    $("frase").textContent = (await (await fetch("/api/demo/health")).json()).phrase;
    await elenco();
  } catch (err) {
    messaggio("Server non raggiungibile: " + err.message, true);
  }
}
avvia();
