"use strict";
// La pagina della demo del login. Qui NON si decide niente: si mandano al server la foto e gli
// eventi della tastiera, e si mostra la sua risposta (outcome, reason, details: vedi login.py).
//
//   accedi()        scatta la foto  -> POST /api/demo/face    -> entra / rifiutato / scrivi la frase
//   mandaFrase()    fine della frase -> POST /api/demo/phrase -> entra / rifiutato
//   pannello(a)     disegna i numeri della risposta nella colonna di destra
//
// Webcam, tastiera e richieste stanno in common.js, usato anche dalla pagina di registrazione.

const num = (x, cifre = 3) => x.toFixed(cifre).replace("-", "−");

let biglietto = null;     // il codice che lega la frase alla foto (lo da' il server)

// ---------- Avvio: frase del protocollo e webcam ----------
async function avvia() {
  try {
    const r = await (await fetch("/api/demo/health")).json();
    $("frase").textContent = r.phrase;
  } catch (err) {
    return messaggio("Server non raggiungibile: " + err.message, true);
  }
  try {
    await accendiWebcam($("video"));
    $("accedi").disabled = false;
  } catch (err) {
    messaggio("Webcam non disponibile: " + err.message, true);
  }
}

// ---------- Stadio 1: la foto ----------
async function accedi() {
  const video = $("video"), foto = $("scatto");
  const blob = await scatta(video, foto);

  video.hidden = true;                               // al posto del video resta la foto scattata
  foto.hidden = false;
  $("pronto").hidden = true;
  pulisciPannello();
  const inizio = Date.now();
  const conta = () => messaggio(`Analizzo il volto… ${Math.floor((Date.now() - inizio) / 1000)} s`);
  conta();
  const orologio = setInterval(conta, 1000);

  const fd = new FormData();
  fd.append("file", blob, "foto.jpg");
  fd.append("bad_webcam", $("scadente").checked);
  try {
    const a = await manda("/api/demo/face", { body: fd });
    rovinaAnteprima(foto, a.factor);
    messaggio("");
    mostra(a);
  } catch (err) {
    ricomincia();
    messaggio(err.message, true);
  } finally {
    clearInterval(orologio);
  }
}

function rovinaAnteprima(foto, fattore) {
  // Fa vedere la foto come l'ha usata il sistema: rimpicciolita `fattore` volte e riportata grande.
  if (fattore <= 1) return;
  const piccola = document.createElement("canvas");
  piccola.width = Math.max(1, Math.floor(foto.width / fattore));
  piccola.height = Math.max(1, Math.floor(foto.height / fattore));
  const c = piccola.getContext("2d");
  c.imageSmoothingQuality = "high";
  c.drawImage(foto, 0, 0, piccola.width, piccola.height);
  foto.getContext("2d").drawImage(piccola, 0, 0, foto.width, foto.height);
}

// ---------- La risposta del server ----------
function mostra(a) {
  pannello(a);
  if (a.outcome === "phrase") {
    biglietto = a.ticket;
    $("seconda").hidden = false;
    azzeraFrase();
    $("campo").disabled = false;
    $("campo").focus();
    return;
  }
  biglietto = null;
  $("seconda").hidden = true;
  $("esito").className = "esito " + a.outcome;
  $("esito").textContent = a.outcome === "accepted" ? `✓ Benvenuto, ${a.person}` : "✕ Accesso negato";
  $("fine").hidden = false;
  $("ancora").focus();
}

function ricomincia() {
  biglietto = null;
  $("video").hidden = false;
  $("scatto").hidden = true;
  $("scatto").width = 0;                             // la foto non resta neanche nella pagina
  $("pronto").hidden = false;
  $("seconda").hidden = true;
  $("fine").hidden = true;
  messaggio("");
  pulisciPannello();
  $("accedi").focus();
}

// ---------- Stadio 2: la frase ----------
const campo = $("campo");
const azzeraFrase = ascoltaFrase(campo, mandaFrase);   // common.js: registra i tasti e avvisa alla fine

async function mandaFrase(eventi) {
  const body = JSON.stringify({ ticket: biglietto, events: eventi });
  campo.disabled = true;
  messaggio("Controllo il ritmo…");
  try {
    const a = await manda("/api/demo/phrase", { headers: { "Content-Type": "application/json" }, body });
    messaggio("");
    mostra(a);
  } catch (err) {
    if (err.stato === 410) {                         // biglietto scaduto: si rifa' la foto
      ricomincia();
      messaggio("È passato troppo tempo: riparti dalla foto.", true);
      return;
    }
    messaggio(err.stato === 422 ? "C'era un errore nella frase: riscrivila." : err.message, true);
    azzeraFrase();
    campo.disabled = false;
    campo.focus();
  }
}

// ---------- Il pannello ----------
function pulisciPannello() {
  for (const id of ["stadio1", "stadio2", "motivo"]) $(id).hidden = true;
  $("vuoto").hidden = false;
}

function elemento(classe, testo = "") {
  const e = document.createElement("div");
  e.className = classe;
  e.textContent = testo;
  return e;
}

function pannello(a) {
  const d = a.details;
  $("vuoto").hidden = true;
  $("stadio1").hidden = false;
  $("candidato").textContent = d.candidate;
  $("quanti").textContent = d.people;
  $("tvolto").textContent = num(d.t_face);

  // classifica: la pista va da 0 alla distanza del piu' lontano
  const largo = Math.max(d.farthest, d.t_face) * 1.02;
  $("classifica").replaceChildren(...d.ranking.flatMap(([nome, dist], i) => {
    const pista = elemento("pista"), barra = elemento("barra"), tacca = elemento("tacca");
    barra.style.width = `${100 * dist / largo}%`;
    tacca.style.left = `${100 * d.t_face / largo}%`;
    pista.append(barra, tacca);
    const riga = [elemento("", nome), pista, elemento("num", num(dist))];
    if (i === 0) riga.forEach((e) => e.classList.add("primo"));
    return riga;
  }));

  const lato = d.srr > 0 ? `(1 − ${num(d.phi_bar)})` : num(d.phi_bar);
  $("conto-srr").textContent =
    `φ    = (${num(d.ranking[1][1])} − ${num(d.d1)}) / ${num(d.farthest)}  =  ${num(d.phi)}\n` +
    `SRR  = (${num(d.phi)} − ${num(d.phi_bar)}) / ${lato}  =  ${d.srr > 0 ? "+" : ""}${num(d.srr, 2)}`;
  $("ago").style.left = `${50 + 50 * d.srr}%`;

  $("stadio2").hidden = d.s_key === undefined;
  if (d.s_key !== undefined) {
    $("conto-fusione").textContent =
      `distanza dal ritmo di ${d.candidate}   ${num(d.s_key, 0)}\n\n` +
      `volto normalizzato       ${num(d.n_face)}   × peso ${num(d.w, 1)}\n` +
      `keystroke normalizzato  ${d.n_key < 0 ? "" : " "}${num(d.n_key).padEnd(5)}   × peso ${num(1 - d.w, 1)}\n` +
      `S_fuso                   ${num(d.s_fused)}   soglia ${num(d.t_fused)}`;
  }
  $("motivo").hidden = false;
  $("testo-motivo").textContent = (a.reason.charAt(0).toUpperCase() + a.reason.slice(1) + ".").replace("<=", "≤");
}

// ---------- Bottoni ----------
$("accedi").addEventListener("click", accedi);
$("ancora").addEventListener("click", ricomincia);
$("mostra-pannello").addEventListener("change", (e) => {
  $("pannello").hidden = !e.target.checked;
  $("pagina").classList.toggle("solo", !e.target.checked);
});
avvia();
