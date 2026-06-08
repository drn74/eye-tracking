# Head Tracker

Stima della posa della testa (Head Pose Estimation) in tempo reale tramite webcam, pensato per controllare un avatar in **Unreal Engine 5** via UDP/OSC.

## Come funziona

Il sistema usa **MediaPipe PoseLandmarker (BlazePose)** per rilevare 7 landmark del corpo — naso, orecchie, angoli della bocca e spalle — e li passa a **`cv2.solvePnP`** di OpenCV per calcolare la rotazione e la posizione della testa nello spazio 3D.

Ogni frame vengono prodotti:
- **Pitch** — inclinazione verticale della testa (su/giù)
- **Yaw** — rotazione orizzontale (sinistra/destra)
- **Distanza** — distanza stimata in centimetri dalla camera
- **Vettore gaze** — direzione normalizzata (x, y, z) dal centro del monitor all'utente

I valori di Pitch/Yaw/Distanza vengono filtrati con un **EMA (Exponential Moving Average)** per eliminare il jitter frame-to-frame.

## Perché BlazePose e non FaceMesh

Il FaceLandmarker lavora in modo affidabile solo entro ~1.5m dalla camera. Oltre quella distanza i landmark facciali diventano troppo piccoli e instabili per una stima accurata. BlazePose è addestrato su corpi interi e mantiene un tracking stabile fino a **4–5 metri**.

## Landmark utilizzati

| ID | Punto | Ruolo |
|----|-------|-------|
| 0 | Naso | Origine del modello 3D |
| 7 | Orecchio sinistro | Stima dello yaw |
| 8 | Orecchio destro | Stima dello yaw |
| 9 | Angolo bocca sinistro | Stabilità verticale |
| 10 | Angolo bocca destro | Stabilità verticale |
| 11 | Spalla sinistra | Ancora di profondità |
| 12 | Spalla destra | Ancora di profondità |

## Interfaccia

La finestra è divisa in due pannelli affiancati:

- **Sinistra** — feed video con landmark sovrapposti (punti verdi) e HUD con Pitch, Yaw, Distanza
- **Destra** — avatar schematico con occhi animati: le pupille si spostano verso la posizione reale dell'utente nello spazio, e una freccia indica la direzione del vettore gaze

In cima alla finestra sono presenti due slider regolabili in tempo reale:

| Slider | Range | Descrizione |
|--------|-------|-------------|
| `Tilt x0.1 deg` | 0–450 → 0.0°–45.0° | Inclinazione verso il basso della camera |
| `Height cm` | 0–100 cm | Altezza della camera rispetto al centro del monitor |

## Sistema di coordinate World

`tvec` da solvePnP (coordinate camera, mm) viene convertito in coordinate mondo con:
1. Rotazione attorno all'asse X del valore di tilt → corregge l'inclinazione della camera
2. Conversione mm → cm
3. Sottrazione dell'origine avatar (centro monitor = `[0, height_cm, 0]`)

Il vettore gaze normalizzato risultante viene stampato in log (livello DEBUG).

## Calibrazione

Per risultati accurati, misurare:
- **Tilt**: angolo di inclinazione verso il basso della webcam rispetto all'orizzontale
- **Height**: distanza verticale tra la camera e il centro del monitor (tipicamente 40–60 cm)

## Requisiti

- Python 3.9+
- Webcam USB o integrata

```
pip install -r requirements.txt
```

## Setup modello MediaPipe

Il file del modello non è incluso nel repository. Scaricarlo con:

```
curl -L -o pose_landmarker.task "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
```

Il file deve trovarsi nella stessa directory di `head_tracker.py`.

## Avvio

```
python head_tracker.py
```

Premi **Q** nella finestra video per uscire.

Per vedere il vettore gaze in console, avviare con logging DEBUG:

```python
# In head_tracker.py, cambiare temporaneamente:
logging.basicConfig(level=logging.DEBUG, ...)
```

## Configurazione

Tutte le costanti configurabili si trovano in cima a `head_tracker.py`:

| Costante | Default | Descrizione |
|----------|---------|-------------|
| `CAMERA_INDEX` | `0` | Indice della webcam |
| `POSE_EMA_ALPHA` | `0.25` | Smoothing EMA (0=fisso, 1=nessuno) |
| `LANDMARK_VISIBILITY_THRESHOLD` | `0.5` | Soglia minima di visibilità landmark |
| `MP_DETECT_CONF` | `0.3` | Confidenza minima di detection |
| `DISTANCE_MAX_CM` | `500` | Distanza massima accettata in cm |

## Struttura del progetto

```
eye-tracking/
├── head_tracker.py          # Script principale
├── pose_landmarker.task     # Modello MediaPipe (da scaricare)
├── requirements.txt         # Dipendenze Python
└── README.md
```
